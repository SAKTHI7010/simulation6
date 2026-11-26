"""Configuration and documented engineering assumptions for Project 6.

All parameters below are configurable prototype assumptions because the source
specification does not provide plant PSD/liberation distributions, separator
geometry, magnetic field strength, slurry velocity, mineral susceptibilities,
partition curves, flotation water recovery, or calibrated iron-ore entrainment
coefficients.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple


@dataclass
class FeedConfig:
    """Synthetic feed generation assumptions (Project 1 ore-domain reuse)."""

    n_particles: int = 3000
    seed: int = 42
    target_p80_um: float = 125.0
    min_size_um: float = 6.0
    max_size_um: float = 260.0
    # Ore-domain blend weights (must sum to 1.0)
    domain_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "hematite-rich": 0.35,
            "quartz-rich": 0.30,
            "blend": 0.35,
        }
    )
    # Liberation distribution control: 1.0 = baseline, >1 = higher liberation
    liberation_degree: float = 1.0


@dataclass
class LiberationConfig:
    """Mineral properties and configurable prototype liberation thresholds."""

    liberated_hematite_min: float = 0.95
    quartz_rich_max: float = 0.05
    hematite_density_kg_m3: float = 5260.0
    quartz_density_kg_m3: float = 2650.0
    # SI dimensionless volume magnetic susceptibility (chi_v)
    hematite_susceptibility_si: float = 3.2e-3
    quartz_susceptibility_si: float = -1.5e-5
    fraction_tolerance: float = 1e-6


@dataclass
class MagneticSeparatorConfig:
    """Coarse magnetic separator force-balance and partition assumptions."""

    magnetic_flux_density_t: float = 1.15
    field_gradient_t_per_m: float = 2800.0
    slurry_viscosity_pa_s: float = 0.0012
    slurry_velocity_m_s: float = 0.18
    drum_radius_m: float = 0.60
    tangential_speed_m_s: float = 1.1
    gravity_angle_deg: float = 35.0
    fluid_density_kg_m3: float = 1150.0
    separator_sharpness: float = 3.6
    cut_force_ratio: float = -0.58


@dataclass
class FlotationConfig:
    """Reverse cationic flotation and HZDR-adapted entrainment assumptions.

    Stream convention:
    - Froth product = Flotation Tailings (quartz/gangue rejected; entrained or
      misreported hematite carried to froth counts as tailings iron loss).
    - Sink/underflow = Final Concentrate (depressed hematite concentrate).

    Entrainment transfer note:
    - Functional form is adapted from HZDR apatite entrainment literature
      (not iron-ore data) and must be recalibrated with iron-ore tests.
    """

    residence_time_min: float = 6.0
    # True flotation rate constants (1/min)
    k_max_quartz: float = 0.60
    k_residual_hematite: float = 0.010
    composite_flotation_exponent: float = 1.35
    optimal_flotation_size_um: float = 65.0
    flotation_size_spread: float = 1.15
    # Water recovery and HZDR-adapted fine-particle entrainment
    water_recovery: float = 0.28
    entrainment_scale: float = 1.15
    entrainment_d50_um: float = 28.0
    entrainment_slope: float = 2.2
    fine_particle_cutoff_um: float = 38.0


@dataclass
class GrindScenarioConfig:
    """Assumptions for the P80 -20% grind-size scenario."""

    p80_reduction_fraction: float = 0.20
    # "differential_comminution" (default) or "proportional_scaling"
    size_transform_method: str = "differential_comminution"
    min_grind_limit_um: float = 4.0
    # Configurable liberation gain strength upon size reduction (0 to 1)
    liberation_gain_strength: float = 0.35


@dataclass
class SimulationConfig:
    """Top-level simulation configuration."""

    feed: FeedConfig = field(default_factory=FeedConfig)
    liberation: LiberationConfig = field(default_factory=LiberationConfig)
    magnetic: MagneticSeparatorConfig = field(default_factory=MagneticSeparatorConfig)
    flotation: FlotationConfig = field(default_factory=FlotationConfig)
    grind: GrindScenarioConfig = field(default_factory=GrindScenarioConfig)
    simulation_seed: int = 2026

    def to_dict(self) -> dict:
        return asdict(self)


# Ordered size bins (µm) for the size-by-liberation loss matrix and heatmap
SIZE_BINS: List[Tuple[str, float, float]] = [
    ("<20 µm", 0.0, 20.0),
    ("20-38 µm", 20.0, 38.0),
    ("38-75 µm", 38.0, 75.0),
    ("75-106 µm", 75.0, 106.0),
    ("106-150 µm", 106.0, 150.0),
    (">150 µm", 150.0, float("inf")),
]

LIBERATION_CLASSES: List[str] = [
    "Liberated hematite",
    "Composite",
    "Quartz-rich",
]

CALIBRATION_DISCLOSURE: dict = {
    "data_origin": "synthetic",
    "calibration_status": "UNCALIBRATED PROTOTYPE ASSUMPTIONS - NOT PLANT CALIBRATED",
    "synthetic_data_note": (
        "All particle records are synthetically generated using a Project 1-style "
        "ore-domain framework (hematite-rich, quartz-rich, blend). Replace with "
        "plant automated-mineralogy (MLA/QEMSCAN) and sampling data before operational use."
    ),
    "magnetic_separator_note": (
        "Machine geometry, magnetic field strength, gradient, slurry velocity, "
        "susceptibility values, and sharpness are assumed parameters (SI convention) "
        "and are not plant-calibrated."
    ),
    "flotation_entrainment_note": (
        "Stream convention: Reverse cationic flotation rejects quartz to froth "
        "(Flotation Tailings) and recovers depressed hematite in underflow "
        "(Final Concentrate). Entrainment follows an HZDR apatite-derived size curve "
        "transferred by assumption to iron ore; recalibrate with iron-ore tests."
    ),
    "liberation_thresholds_note": (
        "Liberation classes (>=0.95 Liberated hematite, <=0.05 Quartz-rich, "
        "intermediate Composite) are configurable prototype thresholds."
    ),
}
