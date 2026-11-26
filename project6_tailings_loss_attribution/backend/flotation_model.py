"""Stage 2: Reverse cationic flotation bank with separate true flotation and entrainment.

Stream direction convention (explicitly defined):
- Reverse cationic flotation floats quartz/silicate gangue into the FROTH, which
  is the FLOTATION TAILINGS stream.
- Depressed hematite remains in the UNDERFLOW/SINK, which is the FINAL CONCENTRATE.
- Therefore, any liberated or composite hematite carried into the froth (either by
  accidental true flotation or by water-recovery-driven fine-particle entrainment)
  reports to Flotation Tailings and is counted as a tailings iron loss.
- Particles routed to Final Concentrate are NEVER counted as tailings losses.

Entrainment calibration note:
- The entrainment size-decay curve is adapted from HZDR apatite entrainment
  literature (not iron-ore data). This transfer assumption is explicit and
  requires iron-ore testwork for operational calibration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.config import FlotationConfig


def _size_flotation_efficiency(size_um: np.ndarray, cfg: FlotationConfig) -> np.ndarray:
    """Log-normal-like size efficiency peaking at intermediate flotation sizes."""
    ratio = np.log(np.maximum(size_um, 1.0) / max(cfg.optimal_flotation_size_um, 1.0))
    return np.exp(-0.5 * np.power(ratio / max(cfg.flotation_size_spread, 0.2), 2))


def _hzdr_adapted_entrainment_factor(
    size_um: np.ndarray, cfg: FlotationConfig
) -> np.ndarray:
    """HZDR apatite-adapted fine-particle entrainment degree (0 to 1).

    Transfer assumption: monotonic sigmoidal decay with particle size,
    approaching 1 for ultrafines and 0 for coarse particles (> ~60 µm).
    """
    return 1.0 / (
        1.0 + np.power(np.maximum(size_um, 0.1) / max(cfg.entrainment_d50_um, 1.0), cfg.entrainment_slope)
    )


def run_reverse_flotation(
    df: pd.DataFrame,
    cfg: FlotationConfig,
    seed: int = 2027,
) -> pd.DataFrame:
    """Simulate reverse cationic flotation on the Magnetic Concentrate stream."""
    out = df.copy()
    rng = np.random.default_rng(seed)

    n = len(out)
    in_mag_conc = (out["mag_stage_stream"] == "Magnetic Concentrate").to_numpy()

    sizes = out["particle_size_um"].to_numpy(dtype=float)
    q_frac = out["quartz_fraction"].to_numpy(dtype=float)
    water_assoc = (
        out["water_association"].to_numpy(dtype=float)
        if "water_association" in out.columns
        else np.ones(n, dtype=float) * 0.5
    )

    # 1. True flotation kinetics (Project 3-style first-order recovery to froth = tailings)
    f_size = _size_flotation_efficiency(sizes, cfg)
    # Quartz has strong cationic amine affinity; liberated hematite has small residual misreporting
    lib_affinity = (
        cfg.k_residual_hematite
        + (cfg.k_max_quartz - cfg.k_residual_hematite)
        * np.power(q_frac, cfg.composite_flotation_exponent)
    )
    k_flot = lib_affinity * f_size
    p_true_flot = 1.0 - np.exp(-k_flot * cfg.residence_time_min)

    # 2. Fine-particle entrainment (water recovery * HZDR-adapted size factor * proxy)
    ent_factor = _hzdr_adapted_entrainment_factor(sizes, cfg)
    proxy_factor = 0.70 + 0.60 * water_assoc  # mean ~1.0 modulation from water_association
    p_entrain = np.clip(
        cfg.water_recovery * cfg.entrainment_scale * ent_factor * proxy_factor,
        0.0,
        0.95,
    )

    # Combined independent probability of reporting to froth (Flotation Tailings)
    p_froth = 1.0 - (1.0 - p_true_flot) * (1.0 - p_entrain)

    # Mask out particles that already exited in Magnetic Tailings
    p_true_flot = np.where(in_mag_conc, p_true_flot, 0.0)
    p_entrain = np.where(in_mag_conc, p_entrain, 0.0)
    p_froth = np.where(in_mag_conc, p_froth, 0.0)

    # Deterministic seeded routing into Final Concentrate vs Flotation Tailings
    u_route = rng.random(n)
    u_mech = rng.random(n)

    to_flot_tail = in_mag_conc & (u_route < p_froth)
    to_final_conc = in_mag_conc & (~to_flot_tail)

    # Conditional mechanism inside froth: entrainment vs true flotation
    # Split proportionally by (p_entrain / (p_entrain + p_true_flot)) so both
    # mechanisms are mutually exclusive and responsive to parameter sweeps.
    denom = p_entrain + p_true_flot
    entrain_share_given_froth = np.divide(
        p_entrain, denom, out=np.zeros_like(denom), where=denom > 0
    )
    froth_via_entrainment = to_flot_tail & (u_mech < entrain_share_given_froth)

    final_stream = np.where(
        ~in_mag_conc,
        "Magnetic Tailings",
        np.where(to_final_conc, "Final Concentrate", "Flotation Tailings"),
    )
    flot_stage_stream = np.where(
        ~in_mag_conc,
        "Not Fed (Magnetic Tailings)",
        np.where(to_final_conc, "Final Concentrate", "Flotation Tailings"),
    )

    out["true_flotation_prob"] = np.round(p_true_flot, 5)
    out["entrainment_prob"] = np.round(p_entrain, 5)
    out["froth_tailings_prob"] = np.round(p_froth, 5)
    out["flot_stage_stream"] = flot_stage_stream
    out["final_stream"] = final_stream
    out["froth_via_entrainment"] = froth_via_entrainment
    out["is_fine_particle"] = sizes <= cfg.fine_particle_cutoff_um
    return out
