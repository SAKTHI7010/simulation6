"""FastAPI backend for Project 6 Tailings Loss Attribution Simulator."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import CALIBRATION_DISCLOSURE, SimulationConfig
from backend.particle_generator import generate_synthetic_feed
from backend.scenarios import (
    run_full_pipeline,
    run_grind_scenario,
    run_sensitivity_experiments,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FRONTEND_DIR = ROOT_DIR / "frontend"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# --- Pydantic request schemas ---
class FeedRequest(BaseModel):
    n_particles: int = Field(default=3000, ge=100, le=25000)
    seed: int = Field(default=42, ge=0)
    target_p80_um: float = Field(default=125.0, gt=10.0, le=400.0)
    hematite_rich_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    quartz_rich_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    blend_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    liberation_degree: float = Field(default=1.0, ge=0.2, le=2.0)


class SimulateRequest(BaseModel):
    # Liberation thresholds
    liberated_hematite_min: Optional[float] = Field(default=None, ge=0.5, le=0.999)
    quartz_rich_max: Optional[float] = Field(default=None, ge=0.001, le=0.4)
    # Magnetic separator parameters
    magnetic_flux_density_t: Optional[float] = Field(default=None, gt=0.05, le=5.0)
    field_gradient_t_per_m: Optional[float] = Field(default=None, gt=0.5, le=5000.0)
    slurry_velocity_m_s: Optional[float] = Field(default=None, gt=0.1, le=10.0)
    separator_sharpness: Optional[float] = Field(default=None, gt=0.2, le=25.0)
    cut_force_ratio: Optional[float] = Field(default=None, ge=-0.8, le=2.0)
    # Reverse flotation & entrainment parameters
    residence_time_min: Optional[float] = Field(default=None, gt=0.5, le=30.0)
    k_max_quartz: Optional[float] = Field(default=None, gt=0.01, le=5.0)
    k_residual_hematite: Optional[float] = Field(default=None, ge=0.0, le=0.2)
    water_recovery: Optional[float] = Field(default=None, ge=0.0, le=0.8)
    entrainment_scale: Optional[float] = Field(default=None, ge=0.0, le=3.0)
    entrainment_d50_um: Optional[float] = Field(default=None, gt=2.0, le=100.0)
    fine_particle_cutoff_um: Optional[float] = Field(default=None, gt=5.0, le=75.0)
    # Optional feed regeneration
    feed: Optional[FeedRequest] = None
    simulation_seed: Optional[int] = Field(default=None, ge=0)


class GrindScenarioRequest(SimulateRequest):
    p80_reduction_fraction: float = Field(default=0.20, gt=0.01, le=0.60)
    size_transform_method: str = Field(default="differential_comminution")
    liberation_gain_strength: float = Field(default=0.35, ge=0.0, le=1.0)


# --- In-memory state store (persisted to data/ and outputs/ CSVs) ---
class AppState:
    def __init__(self) -> None:
        self.config = SimulationConfig()
        self.feed_df: Optional[pd.DataFrame] = None
        self.results_df: Optional[pd.DataFrame] = None
        self.summary: Optional[Dict[str, Any]] = None

    def ensure_initialized(self) -> None:
        if self.feed_df is None:
            self.feed_df = generate_synthetic_feed(
                self.config.feed, self.config.liberation
            )
            self.feed_df.to_csv(DATA_DIR / "synthetic_feed_particles.csv", index=False)
        if self.results_df is None or self.summary is None:
            self.results_df, self.summary = run_full_pipeline(
                self.feed_df, self.config
            )
            self._persist_outputs()

    def _persist_outputs(self) -> None:
        if self.results_df is not None:
            self.results_df.to_csv(OUTPUTS_DIR / "particle_results.csv", index=False)
        if self.summary is not None:
            rows = []
            for mech, vals in self.summary["mechanisms"].items():
                rows.append(
                    {
                        "category": "Loss Mechanism",
                        "name": mech,
                        "particle_count": vals["particle_count"],
                        "particle_mass_mg": vals["particle_mass_mg"],
                        "iron_mass_mg": vals["iron_mass_mg"],
                        "pct_of_feed_iron": vals["loss_pct_of_feed"],
                        "pct_of_tailings_iron": vals["share_of_tailings_pct"],
                    }
                )
            for stream_name, vals in self.summary["streams"].items():
                rows.append(
                    {
                        "category": "Process Stream",
                        "name": stream_name,
                        "particle_count": vals["particle_count"],
                        "particle_mass_mg": vals["total_mass_mg"],
                        "iron_mass_mg": vals["iron_mass_mg"],
                        "pct_of_feed_iron": round(
                            100.0
                            * vals["iron_mass_mg"]
                            / max(self.summary["kpis"]["feed_iron_mass_mg"], 1e-12),
                            4,
                        ),
                        "pct_of_tailings_iron": None,
                    }
                )
            pd.DataFrame(rows).to_csv(OUTPUTS_DIR / "loss_summary.csv", index=False)


state = AppState()

app = FastAPI(
    title="Project 6: Tailings Loss Attribution Simulator",
    version="1.0.0",
    description=(
        "Particle-level mineral processing simulator attributing iron tailings losses "
        "to unliberated composites, misreported liberated hematite, and entrained fines."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _apply_feed_request(cfg: SimulationConfig, req: FeedRequest) -> None:
    total_w = req.hematite_rich_weight + req.quartz_rich_weight + req.blend_weight
    if total_w <= 0:
        raise HTTPException(
            status_code=400, detail="Ore domain weights must sum to a positive value."
        )
    cfg.feed.n_particles = req.n_particles
    cfg.feed.seed = req.seed
    cfg.feed.target_p80_um = req.target_p80_um
    cfg.feed.domain_weights = {
        "hematite-rich": req.hematite_rich_weight / total_w,
        "quartz-rich": req.quartz_rich_weight / total_w,
        "blend": req.blend_weight / total_w,
    }
    cfg.feed.liberation_degree = req.liberation_degree


def _apply_simulate_request(cfg: SimulationConfig, req: SimulateRequest) -> None:
    if req.liberated_hematite_min is not None:
        cfg.liberation.liberated_hematite_min = req.liberated_hematite_min
    if req.quartz_rich_max is not None:
        cfg.liberation.quartz_rich_max = req.quartz_rich_max
    if cfg.liberation.quartz_rich_max >= cfg.liberation.liberated_hematite_min:
        raise HTTPException(
            status_code=400,
            detail="quartz_rich_max must be strictly less than liberated_hematite_min.",
        )

    for attr in [
        "magnetic_flux_density_t",
        "field_gradient_t_per_m",
        "slurry_velocity_m_s",
        "separator_sharpness",
        "cut_force_ratio",
    ]:
        val = getattr(req, attr)
        if val is not None:
            setattr(cfg.magnetic, attr, val)

    for attr in [
        "residence_time_min",
        "k_max_quartz",
        "k_residual_hematite",
        "water_recovery",
        "entrainment_scale",
        "entrainment_d50_um",
        "fine_particle_cutoff_um",
    ]:
        val = getattr(req, attr)
        if val is not None:
            setattr(cfg.flotation, attr, val)

    if req.simulation_seed is not None:
        cfg.simulation_seed = req.simulation_seed


def _filter_particles(
    df: pd.DataFrame,
    min_size: Optional[float] = None,
    max_size: Optional[float] = None,
    min_hem: Optional[float] = None,
    max_hem: Optional[float] = None,
    liberation_class: Optional[str] = None,
    loss_mechanism: Optional[str] = None,
    final_stream: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> Dict[str, Any]:
    sub = df
    if min_size is not None:
        sub = sub[sub["particle_size_um"] >= min_size]
    if max_size is not None:
        sub = sub[sub["particle_size_um"] <= max_size]
    if min_hem is not None:
        sub = sub[sub["hematite_fraction"] >= min_hem]
    if max_hem is not None:
        sub = sub[sub["hematite_fraction"] <= max_hem]
    if liberation_class and liberation_class != "All":
        sub = sub[sub["liberation_class"] == liberation_class]
    if loss_mechanism and loss_mechanism != "All":
        sub = sub[sub["primary_loss_label"] == loss_mechanism]
    if final_stream and final_stream != "All":
        sub = sub[sub["final_stream"] == final_stream]

    total_matched = int(len(sub))
    total_matched_iron = round(float(sub["iron_mass_mg"].sum()), 6)
    page = sub.iloc[offset : offset + limit].copy()
    cols = [
        "particle_id",
        "data_origin",
        "feed_domain",
        "particle_size_um",
        "particle_mass_mg",
        "hematite_fraction",
        "quartz_fraction",
        "liberation_class",
        "density_kg_m3",
        "magnetic_susceptibility",
        "iron_mass_mg",
        "mag_capture_prob",
        "true_flotation_prob",
        "entrainment_prob",
        "final_stream",
        "primary_loss_label",
        "secondary_diagnostic_flag",
    ]
    records = page[cols].to_dict(orient="records")
    return {
        "total_matched": total_matched,
        "total_matched_iron_mg": total_matched_iron,
        "offset": offset,
        "limit": limit,
        "particles": records,
    }


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "project6-tailings-loss-attribution",
        "data_origin": "synthetic",
    }


@app.get("/api/defaults")
def get_defaults() -> Dict[str, Any]:
    default_cfg = SimulationConfig()
    return {
        "defaults": default_cfg.to_dict(),
        "current_config": state.config.to_dict(),
        "calibration_disclosure": CALIBRATION_DISCLOSURE,
    }


@app.post("/api/generate-feed")
def generate_feed_endpoint(req: Optional[FeedRequest] = None) -> Dict[str, Any]:
    if req is not None:
        _apply_feed_request(state.config, req)
    state.feed_df = generate_synthetic_feed(state.config.feed, state.config.liberation)
    state.feed_df.to_csv(DATA_DIR / "synthetic_feed_particles.csv", index=False)
    state.results_df, state.summary = run_full_pipeline(state.feed_df, state.config)
    state._persist_outputs()
    return {
        "status": "generated",
        "data_origin": "synthetic",
        "particle_count": int(len(state.feed_df)),
        "feed_kpis": state.summary["kpis"],
        "domain_counts": state.feed_df["feed_domain"].value_counts().to_dict(),
        "liberation_counts": state.feed_df["liberation_class"].value_counts().to_dict(),
    }


@app.post("/api/simulate")
def simulate_endpoint(req: Optional[SimulateRequest] = None) -> Dict[str, Any]:
    if req is not None:
        if req.feed is not None:
            _apply_feed_request(state.config, req.feed)
            state.feed_df = generate_synthetic_feed(
                state.config.feed, state.config.liberation
            )
            state.feed_df.to_csv(DATA_DIR / "synthetic_feed_particles.csv", index=False)
        _apply_simulate_request(state.config, req)

    state.ensure_initialized()
    assert state.feed_df is not None
    state.results_df, state.summary = run_full_pipeline(state.feed_df, state.config)
    state._persist_outputs()

    sample_particles = _filter_particles(state.results_df, limit=100, offset=0)
    return {
        "config": state.config.to_dict(),
        "summary": state.summary,
        "particle_preview": sample_particles,
    }


@app.post("/api/scenario/grind")
def grind_scenario_endpoint(req: Optional[GrindScenarioRequest] = None) -> Dict[str, Any]:
    if req is not None:
        if req.feed is not None:
            _apply_feed_request(state.config, req.feed)
            state.feed_df = generate_synthetic_feed(
                state.config.feed, state.config.liberation
            )
        _apply_simulate_request(state.config, req)
        state.config.grind.p80_reduction_fraction = req.p80_reduction_fraction
        state.config.grind.size_transform_method = req.size_transform_method
        state.config.grind.liberation_gain_strength = req.liberation_gain_strength

    state.ensure_initialized()
    assert state.feed_df is not None
    result = run_grind_scenario(state.feed_df, state.config)
    return result


@app.post("/api/experiments/sensitivity")
def sensitivity_experiments_endpoint() -> Dict[str, Any]:
    state.ensure_initialized()
    assert state.feed_df is not None
    return run_sensitivity_experiments(state.feed_df, state.config)


@app.get("/api/particles")
def query_particles_endpoint(
    min_size: Optional[float] = Query(default=None),
    max_size: Optional[float] = Query(default=None),
    min_hem: Optional[float] = Query(default=None),
    max_hem: Optional[float] = Query(default=None),
    liberation_class: Optional[str] = Query(default=None),
    loss_mechanism: Optional[str] = Query(default=None),
    final_stream: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    state.ensure_initialized()
    assert state.results_df is not None
    return _filter_particles(
        state.results_df,
        min_size=min_size,
        max_size=max_size,
        min_hem=min_hem,
        max_hem=max_hem,
        liberation_class=liberation_class,
        loss_mechanism=loss_mechanism,
        final_stream=final_stream,
        limit=limit,
        offset=offset,
    )


@app.get("/api/results/particles.csv")
def download_particles_csv() -> Response:
    state.ensure_initialized()
    assert state.results_df is not None
    csv_buf = io.StringIO()
    state.results_df.to_csv(csv_buf, index=False)
    return Response(
        content=csv_buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=particle_results.csv"},
    )


@app.get("/api/results/summary.csv")
def download_summary_csv() -> Response:
    state.ensure_initialized()
    summary_path = OUTPUTS_DIR / "loss_summary.csv"
    if not summary_path.exists():
        state._persist_outputs()
    return Response(
        content=summary_path.read_text(encoding="utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=loss_summary.csv"},
    )


@app.get("/api/results/feed.csv")
def download_feed_csv() -> Response:
    state.ensure_initialized()
    assert state.feed_df is not None
    csv_buf = io.StringIO()
    state.feed_df.to_csv(csv_buf, index=False)
    return Response(
        content=csv_buf.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=synthetic_feed_particles.csv"
        },
    )


# Serve lightweight HTML/CSS/JS frontend
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))
