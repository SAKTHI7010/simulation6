"""Baseline pipeline, P80 -20% grind scenario, and Section 7 sensitivity sweeps."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from backend.config import (
    CALIBRATION_DISCLOSURE,
    GrindScenarioConfig,
    LiberationConfig,
    SimulationConfig,
)
from backend.flotation_model import run_reverse_flotation
from backend.liberation_model import compute_p80_um, enrich_and_validate_particles
from backend.loss_attribution import assign_loss_labels, compute_summary_and_kpis
from backend.magnetic_separator import run_magnetic_separator
from backend.particle_generator import generate_synthetic_feed


def run_full_pipeline(
    feed_df: pd.DataFrame, cfg: SimulationConfig
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run magnetic separation, reverse flotation, and loss attribution."""
    validated = enrich_and_validate_particles(feed_df, cfg.liberation)
    after_mag = run_magnetic_separator(
        validated, cfg.magnetic, seed=cfg.simulation_seed
    )
    after_flot = run_reverse_flotation(
        after_mag, cfg.flotation, seed=cfg.simulation_seed + 1
    )
    attributed = assign_loss_labels(after_flot, cfg.liberation)
    summary = compute_summary_and_kpis(attributed)
    summary["calibration_disclosure"] = CALIBRATION_DISCLOSURE
    summary["stream_convention"] = {
        "magnetic_separator": "Feed -> Magnetic Concentrate (to flotation) + Magnetic Tailings (to final tailings)",
        "reverse_cationic_flotation": (
            "Magnetic Concentrate -> Final Concentrate (underflow/sink, depressed hematite) "
            "+ Flotation Tailings (froth overflow, floated quartz + entrained/misreported hematite)"
        ),
        "entrainment_loss_rule": (
            "Fine liberated hematite carried into Flotation Tailings froth by water recovery "
            "is classified as 'Entrained' tailings loss. Particles in Final Concentrate are never counted as losses."
        ),
    }
    return attributed, summary


def transform_feed_for_grind_p80(
    feed_df: pd.DataFrame,
    grind_cfg: GrindScenarioConfig,
    lib_cfg: LiberationConfig,
    seed: int = 2028,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Transform feed PSD to target P80 = (1 - reduction) * baseline P80.

    Methods:
    - differential_comminution: d_new = d_min + c * max(d - d_min, 0)^0.88,
      solving c via Brent root-finding so mass-weighted P80 hits exact target.
    - proportional_scaling: d_new = max((1 - reduction) * d, d_min).

    Liberation gain assumption:
    - Because finer grinding liberates locked composites without a source-supplied
      equation, a fraction of composites (controlled by liberation_gain_strength)
      splits into mass- and iron-conserving liberated hematite + quartz-rich progeny.
    """
    rng = np.random.default_rng(seed)
    sizes = feed_df["particle_size_um"].to_numpy(dtype=float)
    masses = feed_df["particle_mass_mg"].to_numpy(dtype=float)
    baseline_p80 = compute_p80_um(sizes, masses)
    target_p80 = baseline_p80 * (1.0 - grind_cfg.p80_reduction_fraction)
    d_min = grind_cfg.min_grind_limit_um

    if grind_cfg.size_transform_method == "proportional_scaling":
        scale_factor = 1.0 - grind_cfg.p80_reduction_fraction
        new_sizes = np.maximum(sizes * scale_factor, d_min)
        transform_desc = (
            f"Proportional scaling: d_new = max({scale_factor:.2f} * d_old, {d_min:.1f} µm)"
        )
    else:
        beta = 0.88
        shifted = np.maximum(sizes - d_min, 0.0)

        def p80_err(c: float) -> float:
            cand = np.maximum(d_min + c * np.power(shifted, beta), d_min)
            return compute_p80_um(cand, masses) - target_p80

        c_opt = brentq(p80_err, 0.05, 5.0, xtol=1e-4)
        new_sizes = np.maximum(d_min + c_opt * np.power(shifted, beta), d_min)
        transform_desc = (
            f"Differential comminution: d_new = {d_min:.1f} + {c_opt:.4f} * (d_old - {d_min:.1f})^{beta:.2f}, "
            f"calibrated so mass-weighted P80 = {target_p80:.2f} µm"
        )

    new_sizes = np.round(new_sizes, 3)

    # Recompute water_association for finer sizes
    new_water_assoc = np.clip(
        0.90 / (1.0 + np.power(new_sizes / 28.0, 1.8))
        + rng.normal(0.0, 0.02, size=len(new_sizes)),
        0.02,
        0.99,
    )

    # Mass- and iron-conserving composite liberation split
    h_lib_target = min(0.975, max(lib_cfg.liberated_hematite_min + 0.02, 0.975))
    q_res_target = max(0.025, min(lib_cfg.quartz_rich_max - 0.02, 0.025))

    rows: List[Dict[str, Any]] = []
    strength = float(np.clip(grind_cfg.liberation_gain_strength, 0.0, 1.0))

    h_arr = feed_df["hematite_fraction"].to_numpy(dtype=float)
    q_arr = feed_df["quartz_fraction"].to_numpy(dtype=float)
    id_arr = feed_df["particle_id"].to_numpy()
    dom_arr = feed_df["feed_domain"].to_numpy()
    orig_arr = (
        feed_df["data_origin"].to_numpy()
        if "data_origin" in feed_df.columns
        else np.full(len(feed_df), "synthetic")
    )

    n_split = 0
    for i in range(len(feed_df)):
        h_val = float(h_arr[i])
        m_val = float(masses[i])
        s_old = float(sizes[i])
        s_new = float(new_sizes[i])
        rel_red = max(0.0, 1.0 - s_new / max(s_old, 1e-6))

        is_split_eligible = (q_res_target < h_val < h_lib_target) and (strength > 0.0)
        p_split = np.clip(strength * (rel_red / 0.20) * 0.65, 0.0, 0.90)

        if is_split_eligible and rng.random() < p_split:
            n_split += 1
            # Conserve total mass (m_a + m_b = m_val) and iron mass (m_a*h_lib + m_b*q_res = m_val*h_val)
            m_a = m_val * (h_val - q_res_target) / (h_lib_target - q_res_target)
            m_b = m_val - m_a
            if m_a > 1e-9 and m_b > 1e-9:
                rows.append(
                    {
                        "particle_id": f"{id_arr[i]}-H",
                        "data_origin": orig_arr[i],
                        "feed_domain": dom_arr[i],
                        "particle_size_um": s_new,
                        "particle_mass_mg": m_a,
                        "hematite_fraction": round(h_lib_target, 6),
                        "quartz_fraction": round(1.0 - h_lib_target, 6),
                        "water_association": round(float(new_water_assoc[i]), 4),
                    }
                )
                rows.append(
                    {
                        "particle_id": f"{id_arr[i]}-Q",
                        "data_origin": orig_arr[i],
                        "feed_domain": dom_arr[i],
                        "particle_size_um": s_new,
                        "particle_mass_mg": m_b,
                        "hematite_fraction": round(q_res_target, 6),
                        "quartz_fraction": round(1.0 - q_res_target, 6),
                        "water_association": round(float(new_water_assoc[i]), 4),
                    }
                )
                continue

        rows.append(
            {
                "particle_id": str(id_arr[i]),
                "data_origin": orig_arr[i],
                "feed_domain": dom_arr[i],
                "particle_size_um": s_new,
                "particle_mass_mg": m_val,
                "hematite_fraction": round(h_val, 6),
                "quartz_fraction": round(float(q_arr[i]), 6),
                "water_association": round(float(new_water_assoc[i]), 4),
            }
        )

    scenario_df = pd.DataFrame(rows)
    scenario_df = enrich_and_validate_particles(scenario_df, lib_cfg)
    actual_p80 = compute_p80_um(
        scenario_df["particle_size_um"].to_numpy(dtype=float),
        scenario_df["particle_mass_mg"].to_numpy(dtype=float),
    )

    metadata = {
        "baseline_p80_um": round(baseline_p80, 3),
        "target_p80_um": round(target_p80, 3),
        "actual_scenario_p80_um": round(actual_p80, 3),
        "size_transform_method": grind_cfg.size_transform_method,
        "size_transform_description": transform_desc,
        "liberation_gain_strength": strength,
        "composite_particles_liberated_count": n_split,
        "liberation_assumption_note": (
            "Assumed configurable liberation-vs-size split conserving total particle mass "
            "and hematite iron mass; not derived from plant breakage/liberation data."
        ),
    }
    return scenario_df, metadata


def _delta(base_val: float, scen_val: float) -> Dict[str, float]:
    abs_chg = scen_val - base_val
    rel_chg = (100.0 * abs_chg / base_val) if abs(base_val) > 1e-12 else 0.0
    return {
        "baseline": round(base_val, 4),
        "scenario": round(scen_val, 4),
        "absolute_change": round(abs_chg, 4),
        "relative_change_pct": round(rel_chg, 2),
    }


def run_grind_scenario(
    feed_df: pd.DataFrame, cfg: SimulationConfig
) -> Dict[str, Any]:
    """Compare Baseline vs P80 -20% grind scenario and quantify loss conversion."""
    _, base_summary = run_full_pipeline(feed_df, cfg)
    scen_feed, transform_meta = transform_feed_for_grind_p80(
        feed_df, cfg.grind, cfg.liberation, seed=cfg.simulation_seed + 10
    )
    _, scen_summary = run_full_pipeline(scen_feed, cfg)

    bk = base_summary["kpis"]
    sk = scen_summary["kpis"]
    bm = base_summary["mechanisms"]
    sm = scen_summary["mechanisms"]

    comparison = {
        "feed_p80_um": _delta(bk["feed_p80_um"], sk["feed_p80_um"]),
        "liberated_hematite_mass_pct": _delta(
            bk["liberated_hematite_mass_pct"], sk["liberated_hematite_mass_pct"]
        ),
        "liberated_iron_share_pct": _delta(
            bk["liberated_iron_share_pct"], sk["liberated_iron_share_pct"]
        ),
        "unliberated_iron_loss_mg": _delta(
            bm["Unliberated"]["iron_mass_mg"], sm["Unliberated"]["iron_mass_mg"]
        ),
        "misreported_iron_loss_mg": _delta(
            bm["Misreported"]["iron_mass_mg"], sm["Misreported"]["iron_mass_mg"]
        ),
        "entrained_iron_loss_mg": _delta(
            bm["Entrained"]["iron_mass_mg"], sm["Entrained"]["iron_mass_mg"]
        ),
        "total_tailings_iron_loss_mg": _delta(
            bk["tailings_iron_mass_mg"], sk["tailings_iron_mass_mg"]
        ),
        "total_iron_loss_pct": _delta(
            bk["total_iron_loss_pct"], sk["total_iron_loss_pct"]
        ),
        "iron_recovery_pct": _delta(
            bk["iron_recovery_pct"], sk["iron_recovery_pct"]
        ),
    }

    return {
        "baseline": base_summary,
        "scenario": scen_summary,
        "transform_metadata": transform_meta,
        "comparison": comparison,
    }


def run_sensitivity_experiments(
    feed_df: pd.DataFrame, cfg: SimulationConfig
) -> Dict[str, Any]:
    """Run Section 7 experiments: magnetic sharpness, entrainment, and liberation sweeps."""
    # 1. Magnetic sharpness sweep at fixed feed
    sharpness_values = [1.0, 2.0, 3.5, 5.5, 8.0, 11.0]
    mag_sweep: List[Dict[str, Any]] = []
    for s_val in sharpness_values:
        c = deepcopy(cfg)
        c.magnetic.separator_sharpness = s_val
        _, res = run_full_pipeline(feed_df, c)
        mag_conc_fe = res["streams"]["magnetic_concentrate"]["iron_mass_mg"]
        feed_fe = res["kpis"]["feed_iron_mass_mg"]
        mag_sweep.append(
            {
                "parameter_value": s_val,
                "mag_iron_recovery_pct": round(100.0 * mag_conc_fe / feed_fe, 2),
                "total_iron_loss_pct": res["kpis"]["total_iron_loss_pct"],
                "unliberated_loss_pct": res["mechanisms"]["Unliberated"]["loss_pct_of_feed"],
                "misreported_loss_pct": res["mechanisms"]["Misreported"]["loss_pct_of_feed"],
                "entrained_loss_pct": res["mechanisms"]["Entrained"]["loss_pct_of_feed"],
            }
        )

    # 2. Entrainment / water-recovery sweep at fixed feed
    water_values = [0.08, 0.16, 0.24, 0.32, 0.40, 0.48]
    ent_sweep: List[Dict[str, Any]] = []
    for w_val in water_values:
        c = deepcopy(cfg)
        c.flotation.water_recovery = w_val
        _, res = run_full_pipeline(feed_df, c)
        ent_sweep.append(
            {
                "parameter_value": w_val,
                "total_iron_loss_pct": res["kpis"]["total_iron_loss_pct"],
                "unliberated_loss_pct": res["mechanisms"]["Unliberated"]["loss_pct_of_feed"],
                "misreported_loss_pct": res["mechanisms"]["Misreported"]["loss_pct_of_feed"],
                "entrained_loss_pct": res["mechanisms"]["Entrained"]["loss_pct_of_feed"],
            }
        )

    # 3. Liberation degree sensitivity (regenerates synthetic feed across liberation degrees)
    lib_values = [0.55, 0.78, 1.0, 1.22, 1.45]
    lib_sweep: List[Dict[str, Any]] = []
    for l_val in lib_values:
        c = deepcopy(cfg)
        c.feed.liberation_degree = l_val
        f_df = generate_synthetic_feed(c.feed, c.liberation)
        _, res = run_full_pipeline(f_df, c)
        lib_sweep.append(
            {
                "parameter_value": l_val,
                "liberated_iron_share_pct": res["kpis"]["liberated_iron_share_pct"],
                "total_iron_loss_pct": res["kpis"]["total_iron_loss_pct"],
                "unliberated_loss_pct": res["mechanisms"]["Unliberated"]["loss_pct_of_feed"],
                "misreported_loss_pct": res["mechanisms"]["Misreported"]["loss_pct_of_feed"],
                "entrained_loss_pct": res["mechanisms"]["Entrained"]["loss_pct_of_feed"],
            }
        )

    return {
        "magnetic_sharpness_sweep": mag_sweep,
        "entrainment_water_recovery_sweep": ent_sweep,
        "liberation_degree_sweep": lib_sweep,
    }
