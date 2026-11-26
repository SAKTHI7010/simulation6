"""Automated tests for mass conservation, loss attribution, bounds, reproducibility, and API."""

from __future__ import annotations

import asyncio
from copy import deepcopy

import httpx
import numpy as np
import pytest

from backend.config import SimulationConfig
from backend.liberation_model import enrich_and_validate_particles
from backend.main import app
from backend.particle_generator import generate_synthetic_feed
from backend.scenarios import (
    run_full_pipeline,
    run_grind_scenario,
    run_sensitivity_experiments,
    transform_feed_for_grind_p80,
)


def test_reproducible_synthetic_feed_and_bounds():
    cfg = SimulationConfig()
    df1 = generate_synthetic_feed(cfg.feed, cfg.liberation)
    df2 = generate_synthetic_feed(cfg.feed, cfg.liberation)

    assert len(df1) == cfg.feed.n_particles
    assert df1.equals(df2)
    assert (df1["data_origin"] == "synthetic").all()
    assert (df1["particle_size_um"] > 0).all()
    assert (df1["particle_mass_mg"] > 0).all()
    assert np.allclose(
        df1["hematite_fraction"] + df1["quartz_fraction"], 1.0, atol=1e-6
    )
    assert set(df1["liberation_class"].unique()).issubset(
        {"Liberated hematite", "Composite", "Quartz-rich"}
    )


def test_mineral_fraction_validation_rejects_bad_closure():
    cfg = SimulationConfig()
    df = generate_synthetic_feed(cfg.feed, cfg.liberation).head(10).copy()
    df.loc[df.index[0], "quartz_fraction"] = 0.99
    with pytest.raises(ValueError, match="closure"):
        enrich_and_validate_particles(df, cfg.liberation)


def test_mass_and_iron_conservation_and_exclusive_labels():
    cfg = SimulationConfig()
    feed = generate_synthetic_feed(cfg.feed, cfg.liberation)
    results, summary = run_full_pipeline(feed, cfg)

    mb = summary["mass_balance"]
    assert abs(mb["stage1_mass_closure_error_mg"]) < 1e-6
    assert abs(mb["stage1_iron_closure_error_mg"]) < 1e-6
    assert abs(mb["stage2_mass_closure_error_mg"]) < 1e-6
    assert abs(mb["stage2_iron_closure_error_mg"]) < 1e-6
    assert abs(mb["overall_mass_closure_error_mg"]) < 1e-6
    assert abs(mb["overall_iron_closure_error_mg"]) < 1e-6
    assert abs(mb["mechanism_iron_closure_error_mg"]) < 1e-6

    # Concentrate particles must never be counted as tailings loss
    conc = results[results["final_stream"] == "Final Concentrate"]
    assert (conc["primary_loss_label"] == "None (Concentrate)").all()

    # Every iron-bearing tailings particle gets exactly one exclusive mechanism label
    iron_tails = results[
        results["final_stream"].isin(["Magnetic Tailings", "Flotation Tailings"])
        & (results["hematite_fraction"] > 0)
    ]
    assert set(iron_tails["primary_loss_label"].unique()).issubset(
        {"Unliberated", "Misreported", "Entrained"}
    )
    assert iron_tails["primary_loss_label"].notna().all()


def test_grind_p80_minus_20_conservation_and_target_p80():
    cfg = SimulationConfig()
    feed = generate_synthetic_feed(cfg.feed, cfg.liberation)
    scen_feed, meta = transform_feed_for_grind_p80(
        feed, cfg.grind, cfg.liberation, seed=cfg.simulation_seed
    )

    # Scenario P80 must match 0.80 * baseline P80 within 0.5%
    expected_p80 = 0.80 * meta["baseline_p80_um"]
    assert abs(meta["actual_scenario_p80_um"] - expected_p80) / expected_p80 < 0.005

    # Total mass and total iron mass must be conserved across liberation split
    assert np.isclose(
        feed["particle_mass_mg"].sum(), scen_feed["particle_mass_mg"].sum(), rtol=1e-6
    )
    assert np.isclose(
        feed["iron_mass_mg"].sum(), scen_feed["iron_mass_mg"].sum(), rtol=1e-5
    )

    grind_res = run_grind_scenario(feed, cfg)
    comp = grind_res["comparison"]
    assert abs(comp["feed_p80_um"]["relative_change_pct"] + 20.0) < 0.5
    assert comp["liberated_iron_share_pct"]["absolute_change"] > 0


def test_sensitivity_experiments_physical_trends():
    cfg = SimulationConfig()
    feed = generate_synthetic_feed(cfg.feed, cfg.liberation)
    sens = run_sensitivity_experiments(feed, cfg)

    ent_rows = sens["entrainment_water_recovery_sweep"]
    # Higher water recovery increases entrained loss
    assert ent_rows[-1]["entrained_loss_pct"] > ent_rows[0]["entrained_loss_pct"]

    lib_rows = sens["liberation_degree_sweep"]
    # Higher liberation degree reduces unliberated composite loss
    assert lib_rows[-1]["unliberated_loss_pct"] < lib_rows[0]["unliberated_loss_pct"]


def test_fastapi_endpoints_end_to_end():
    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            r_def = await client.get("/api/defaults")
            assert r_def.status_code == 200
            assert "calibration_disclosure" in r_def.json()

            r_gen = await client.post(
                "/api/generate-feed",
                json={"n_particles": 600, "seed": 7, "target_p80_um": 120.0},
            )
            assert r_gen.status_code == 200
            assert r_gen.json()["particle_count"] == 600

            r_sim = await client.post("/api/simulate", json={"water_recovery": 0.30})
            assert r_sim.status_code == 200
            sim_data = r_sim.json()
            assert abs(sim_data["summary"]["mass_balance"]["overall_iron_closure_error_mg"]) < 1e-6

            r_grind = await client.post(
                "/api/scenario/grind",
                json={"p80_reduction_fraction": 0.20, "liberation_gain_strength": 0.35},
            )
            assert r_grind.status_code == 200
            assert "comparison" in r_grind.json()

            r_pcsv = await client.get("/api/results/particles.csv")
            assert r_pcsv.status_code == 200
            assert "primary_loss_label" in r_pcsv.text

            r_scsv = await client.get("/api/results/summary.csv")
            assert r_scsv.status_code == 200
            assert "Unliberated" in r_scsv.text

            r_root = await client.get("/")
            assert r_root.status_code == 200
            assert "Tailings Loss Attribution" in r_root.text

    asyncio.run(_run())
