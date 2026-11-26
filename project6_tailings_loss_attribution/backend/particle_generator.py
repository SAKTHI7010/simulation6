"""Reproducible synthetic particle-level feed generator (Project 1 ore-domain reuse).

All generated records are explicitly tagged with data_origin="synthetic".
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from backend.config import FeedConfig, LiberationConfig, SIZE_BINS
from backend.liberation_model import compute_p80_um, enrich_and_validate_particles


def _rosin_rammler_cdf(size_um: np.ndarray, d63: float, n_spread: float) -> np.ndarray:
    """Rosin-Rammler cumulative mass passing fraction."""
    return 1.0 - np.exp(-np.power(size_um / d63, n_spread))


def _d63_for_target_p80(target_p80: float, n_spread: float) -> float:
    """Compute Rosin-Rammler characteristic size d63 so that F(P80) = 0.80."""
    # 1 - exp(-(p80/d63)^n) = 0.80 => (p80/d63)^n = ln(5)
    return float(target_p80 / np.power(np.log(5.0), 1.0 / n_spread))


def _sample_domain_hematite_fraction(
    rng: np.random.Generator,
    domains: np.ndarray,
    sizes_um: np.ndarray,
    liberation_degree: float,
) -> np.ndarray:
    """Generate size-aware mineral fractions across Project 1 ore domains.

    Finer particles are progressively more likely to be liberated; coarse
    particles carry higher unliberated composite probability.
    """
    n = len(domains)
    h_frac = np.zeros(n, dtype=float)

    # Size-based liberation probability factor: rises at finer particle sizes
    # At 20 µm -> ~0.78, at 75 µm -> ~0.50, at 150 µm -> ~0.27 (scaled by liberation_degree)
    base_lib_prob = np.clip(
        (1.0 / (1.0 + np.power(sizes_um / 72.0, 1.1))) * liberation_degree,
        0.05,
        0.96,
    )

    for i in range(n):
        dom = domains[i]
        p_lib = base_lib_prob[i]
        is_liberated = rng.random() < p_lib

        if dom == "hematite-rich":
            if is_liberated:
                # Mostly liberated hematite, small fraction liberated quartz
                if rng.random() < 0.82:
                    h_frac[i] = rng.uniform(0.955, 1.0)
                else:
                    h_frac[i] = rng.uniform(0.0, 0.045)
            else:
                # Hematite-leaning composite
                h_frac[i] = float(np.clip(rng.beta(4.2, 2.0), 0.06, 0.945))
        elif dom == "quartz-rich":
            if is_liberated:
                if rng.random() < 0.78:
                    h_frac[i] = rng.uniform(0.0, 0.045)
                else:
                    h_frac[i] = rng.uniform(0.955, 1.0)
            else:
                # Quartz-leaning composite with locked hematite inclusions
                h_frac[i] = float(np.clip(rng.beta(1.9, 4.5), 0.06, 0.945))
        else:  # blend
            if is_liberated:
                if rng.random() < 0.52:
                    h_frac[i] = rng.uniform(0.955, 1.0)
                else:
                    h_frac[i] = rng.uniform(0.0, 0.045)
            else:
                h_frac[i] = float(np.clip(rng.beta(2.3, 2.3), 0.06, 0.945))

    return np.round(h_frac, 6)


def generate_synthetic_feed(
    feed_cfg: FeedConfig, lib_cfg: LiberationConfig
) -> pd.DataFrame:
    """Generate a reproducible synthetic feed particle dataset.

    Stratified across size bins so every size class has stable statistics while
    preserving a Rosin-Rammler mass-weighted PSD calibrated to target_p80_um.
    """
    rng = np.random.default_rng(feed_cfg.seed)
    n_total = int(feed_cfg.n_particles)
    if n_total < 60:
        raise ValueError("n_particles must be at least 60 for stratified size coverage.")

    # Normalize ore-domain weights
    dom_names = list(feed_cfg.domain_weights.keys())
    dom_probs = np.array([feed_cfg.domain_weights[k] for k in dom_names], dtype=float)
    dom_probs = dom_probs / dom_probs.sum()

    # Rosin-Rammler PSD parameters calibrated to target_p80_um
    rr_slope = 1.45
    d63 = _d63_for_target_p80(feed_cfg.target_p80_um, rr_slope)

    # Stratified counts across the 6 reporting size bins
    n_bins = len(SIZE_BINS)
    counts = np.full(n_bins, n_total // n_bins, dtype=int)
    counts[: n_total % n_bins] += 1

    sizes_list = []
    masses_list = []

    cdf_min = float(_rosin_rammler_cdf(np.array([feed_cfg.min_size_um]), d63, rr_slope)[0])
    cdf_max = float(_rosin_rammler_cdf(np.array([feed_cfg.max_size_um]), d63, rr_slope)[0])
    cdf_span = max(cdf_max - cdf_min, 1e-9)

    total_target_feed_mass_mg = float(n_total) * 1.0  # 1.0 mg average parcel mass

    for bin_idx, (_, lo, hi) in enumerate(SIZE_BINS):
        k = int(counts[bin_idx])
        eff_lo = max(lo, feed_cfg.min_size_um)
        eff_hi = min(hi, feed_cfg.max_size_um) if not np.isinf(hi) else feed_cfg.max_size_um
        if eff_hi <= eff_lo:
            eff_hi = eff_lo + 5.0

        # Sample sizes smoothly within bin
        s_bin = rng.uniform(eff_lo, eff_hi, size=k)
        sizes_list.append(s_bin)

        # Target mass share for this bin from truncated Rosin-Rammler CDF
        c_lo = float(_rosin_rammler_cdf(np.array([eff_lo]), d63, rr_slope)[0])
        c_hi = float(_rosin_rammler_cdf(np.array([eff_hi]), d63, rr_slope)[0])
        bin_mass_frac = max((c_hi - c_lo) / cdf_span, 1e-4)
        bin_total_mass = total_target_feed_mass_mg * bin_mass_frac

        # Intra-bin particle mass variation proportional to local volume variation
        rel_vol = np.power(s_bin / np.mean(s_bin), 1.2) * rng.uniform(0.85, 1.15, size=k)
        m_bin = bin_total_mass * (rel_vol / rel_vol.sum())
        masses_list.append(m_bin)

    sizes_um = np.concatenate(sizes_list)
    masses_mg = np.concatenate(masses_list)

    # Shuffle order reproducibly so particle IDs aren't sorted by size
    perm = rng.permutation(n_total)
    sizes_um = np.round(sizes_um[perm], 3)
    masses_mg = masses_mg[perm]

    domains = rng.choice(dom_names, size=n_total, p=dom_probs)
    hematite_frac = _sample_domain_hematite_fraction(
        rng, domains, sizes_um, feed_cfg.liberation_degree
    )
    quartz_frac = np.round(1.0 - hematite_frac, 6)

    # Incorporate density effect slightly into parcel mass while keeping mass-based P80 aligned
    # Compute preliminary density for physical coupling
    inv_rho = (
        hematite_frac / lib_cfg.hematite_density_kg_m3
        + quartz_frac / lib_cfg.quartz_density_kg_m3
    )
    rho_mix = 1.0 / inv_rho
    masses_mg = masses_mg * (rho_mix / 3750.0)
    masses_mg = np.round(masses_mg * (total_target_feed_mass_mg / masses_mg.sum()), 6)

    # Water association proxy (0-1): higher for finer particles with high specific surface
    water_assoc = np.clip(
        0.90 / (1.0 + np.power(sizes_um / 28.0, 1.8)) + rng.normal(0.0, 0.04, size=n_total),
        0.02,
        0.99,
    )

    particle_ids = [f"SYN-{i + 1:05d}" for i in range(n_total)]

    df = pd.DataFrame(
        {
            "particle_id": particle_ids,
            "data_origin": "synthetic",
            "feed_domain": domains,
            "particle_size_um": sizes_um,
            "particle_mass_mg": masses_mg,
            "hematite_fraction": hematite_frac,
            "quartz_fraction": quartz_frac,
            "water_association": np.round(water_assoc, 4),
        }
    )

    df = enrich_and_validate_particles(df, lib_cfg)
    # Fine-tune particle sizes slightly if needed so empirical P80 matches target within ~2%
    emp_p80 = compute_p80_um(
        df["particle_size_um"].to_numpy(), df["particle_mass_mg"].to_numpy()
    )
    if emp_p80 > 0:
        scale_corr = feed_cfg.target_p80_um / emp_p80
        # Apply gentle correction only if drift > 3%
        if abs(scale_corr - 1.0) > 0.03:
            df["particle_size_um"] = np.round(
                np.clip(df["particle_size_um"] * scale_corr, 2.0, 500.0), 3
            )
            df = enrich_and_validate_particles(df, lib_cfg)

    return df
