"""Stage 1: Coarse magnetic separator force-balance and partition model.

Conceptual force balance required by specification:
    F_net = F_magnetic - F_drag - F_gravity_component - F_centrifugal_component

All machine geometry, field strength, slurry velocity, and susceptibility
settings are configurable prototype assumptions (not plant-calibrated).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.config import MagneticSeparatorConfig

MU_0 = 4.0 * np.pi * 1e-7  # Vacuum permeability (H/m)
GRAVITY = 9.81  # m/s^2


def run_magnetic_separator(
    df: pd.DataFrame,
    cfg: MagneticSeparatorConfig,
    seed: int = 2026,
) -> pd.DataFrame:
    """Evaluate force balance and route particles to Magnetic Concentrate or Magnetic Tailings.

    Uses deterministic seeded Monte Carlo routing per particle so total mass and
    iron mass are strictly conserved and every tailings particle remains intact
    for mutually exclusive loss attribution.
    """
    out = df.copy()
    rng = np.random.default_rng(seed)

    d_m = out["particle_size_um"].to_numpy(dtype=float) * 1e-6
    vol_m3 = (np.pi / 6.0) * np.power(d_m, 3)
    rho_p = out["density_kg_m3"].to_numpy(dtype=float)
    chi_eff = np.maximum(out["magnetic_susceptibility"].to_numpy(dtype=float), 0.0)

    # 1. Magnetic attractive force (N): F_mag = (chi * V * B * grad_B) / mu_0
    f_magnetic = (
        chi_eff
        * vol_m3
        * cfg.magnetic_flux_density_t
        * cfg.field_gradient_t_per_m
        / MU_0
    )

    # 2. Fluid drag force opposing capture (N): Stokes-like drag term
    f_drag = 3.0 * np.pi * cfg.slurry_viscosity_pa_s * d_m * cfg.slurry_velocity_m_s

    # 3. Effective gravity detachment component (N)
    delta_rho = np.maximum(rho_p - cfg.fluid_density_kg_m3, 0.0)
    sin_alpha = np.sin(np.deg2rad(cfg.gravity_angle_deg))
    f_gravity = delta_rho * vol_m3 * GRAVITY * sin_alpha

    # 4. Centrifugal detachment force (N): m_eff * v_t^2 / R
    f_centrifugal = (
        delta_rho * vol_m3 * (cfg.tangential_speed_m_s ** 2) / max(cfg.drum_radius_m, 0.05)
    )

    # Required conceptual force balance
    f_opposing = f_drag + f_gravity + f_centrifugal
    f_net = f_magnetic - f_opposing

    # Dimensionless normalized net force ratio for scale-invariant partition curve
    # Positive values mean magnetic force exceeds opposing hydrodynamic/inertial forces
    force_ratio = f_net / np.maximum(f_opposing, 1e-24)

    # Logistic capture probability with configurable separator sharpness
    exponent = np.clip(
        -cfg.separator_sharpness * (force_ratio - cfg.cut_force_ratio),
        -40.0,
        40.0,
    )
    p_capture = 1.0 / (1.0 + np.exp(exponent))

    # Route particle: Magnetic Concentrate vs Magnetic Tailings
    draws = rng.random(len(out))
    to_mag_conc = draws < p_capture

    out["f_magnetic_n"] = f_magnetic
    out["f_drag_n"] = f_drag
    out["f_gravity_n"] = f_gravity
    out["f_centrifugal_n"] = f_centrifugal
    out["f_net_n"] = f_net
    out["mag_force_ratio"] = np.round(force_ratio, 4)
    out["mag_capture_prob"] = np.round(p_capture, 5)
    out["mag_stage_stream"] = np.where(
        to_mag_conc, "Magnetic Concentrate", "Magnetic Tailings"
    )
    return out
