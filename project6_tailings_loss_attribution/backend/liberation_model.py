"""Mineral fraction validation, density/susceptibility models, and liberation classes."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from backend.config import LiberationConfig, SIZE_BINS


def classify_liberation(
    hematite_fraction: np.ndarray, cfg: LiberationConfig
) -> np.ndarray:
    """Assign prototype liberation class from hematite fraction."""
    conditions = [
        hematite_fraction >= cfg.liberated_hematite_min,
        hematite_fraction <= cfg.quartz_rich_max,
    ]
    choices = ["Liberated hematite", "Quartz-rich"]
    return np.select(conditions, choices, default="Composite")


def compute_volume_fractions(
    hematite_mass_fraction: np.ndarray, cfg: LiberationConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert mass-basis mineral fractions to volume fractions."""
    quartz_mass_fraction = 1.0 - hematite_mass_fraction
    v_h = hematite_mass_fraction / cfg.hematite_density_kg_m3
    v_q = quartz_mass_fraction / cfg.quartz_density_kg_m3
    v_tot = v_h + v_q
    return v_h / v_tot, v_q / v_tot


def compute_mixture_density(
    hematite_mass_fraction: np.ndarray, cfg: LiberationConfig
) -> np.ndarray:
    """Compute particle mixture density (kg/m^3) on a mass-fraction basis."""
    quartz_mass_fraction = 1.0 - hematite_mass_fraction
    inv_rho = (
        hematite_mass_fraction / cfg.hematite_density_kg_m3
        + quartz_mass_fraction / cfg.quartz_density_kg_m3
    )
    return 1.0 / inv_rho


def compute_effective_susceptibility(
    hematite_mass_fraction: np.ndarray, cfg: LiberationConfig
) -> np.ndarray:
    """Compute effective SI dimensionless volume magnetic susceptibility."""
    vol_h, vol_q = compute_volume_fractions(hematite_mass_fraction, cfg)
    return (
        vol_h * cfg.hematite_susceptibility_si
        + vol_q * cfg.quartz_susceptibility_si
    )


def assign_size_bin(particle_size_um: np.ndarray) -> np.ndarray:
    """Map particle sizes (µm) to ordered reporting size bins."""
    labels = np.empty(len(particle_size_um), dtype=object)
    for name, low, high in SIZE_BINS:
        if np.isinf(high):
            mask = particle_size_um >= low
        else:
            mask = (particle_size_um >= low) & (particle_size_um < high)
        labels[mask] = name
    return labels


def compute_p80_um(
    particle_size_um: np.ndarray, particle_mass_mg: np.ndarray
) -> float:
    """Compute mass-weighted 80% passing size (P80 in µm)."""
    if len(particle_size_um) == 0:
        return 0.0
    order = np.argsort(particle_size_um)
    sizes = particle_size_um[order]
    masses = particle_mass_mg[order]
    cum_mass = np.cumsum(masses)
    total_mass = cum_mass[-1]
    if total_mass <= 0:
        return 0.0
    target = 0.80 * total_mass
    idx = int(np.searchsorted(cum_mass, target))
    idx = min(idx, len(sizes) - 1)
    if idx == 0:
        return float(sizes[0])
    m0 = cum_mass[idx - 1]
    m1 = cum_mass[idx]
    if m1 <= m0:
        return float(sizes[idx])
    frac = (target - m0) / (m1 - m0)
    return float(sizes[idx - 1] + frac * (sizes[idx] - sizes[idx - 1]))


def enrich_and_validate_particles(
    df: pd.DataFrame, cfg: LiberationConfig
) -> pd.DataFrame:
    """Validate mineral fractions, positive size/mass, and derive physical fields."""
    out = df.copy()

    required_cols = [
        "particle_id",
        "feed_domain",
        "particle_size_um",
        "particle_mass_mg",
        "hematite_fraction",
        "quartz_fraction",
    ]
    missing = [c for c in required_cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required particle columns: {missing}")

    if (out["particle_size_um"] <= 0).any():
        raise ValueError("All particle_size_um values must be strictly positive.")
    if (out["particle_mass_mg"] <= 0).any():
        raise ValueError("All particle_mass_mg values must be strictly positive.")
    if ((out["hematite_fraction"] < 0) | (out["hematite_fraction"] > 1)).any():
        raise ValueError("hematite_fraction must lie within [0, 1].")
    if ((out["quartz_fraction"] < 0) | (out["quartz_fraction"] > 1)).any():
        raise ValueError("quartz_fraction must lie within [0, 1].")

    frac_sum = out["hematite_fraction"] + out["quartz_fraction"]
    if (np.abs(frac_sum - 1.0) > cfg.fraction_tolerance).any():
        raise ValueError(
            "Two-mineral closure violated: hematite_fraction + quartz_fraction != 1."
        )

    h = out["hematite_fraction"].to_numpy(dtype=float)
    s = out["particle_size_um"].to_numpy(dtype=float)
    m = out["particle_mass_mg"].to_numpy(dtype=float)

    out["liberation_class"] = classify_liberation(h, cfg)
    out["density_kg_m3"] = np.round(compute_mixture_density(h, cfg), 2)
    out["magnetic_susceptibility"] = compute_effective_susceptibility(h, cfg)
    out["iron_mass_mg"] = m * h
    out["size_bin"] = assign_size_bin(s)
    if "data_origin" not in out.columns:
        out["data_origin"] = "synthetic"
    return out
