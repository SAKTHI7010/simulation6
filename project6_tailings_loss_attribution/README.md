# Project 6 — Tailings Loss Attribution: Unliberated vs Misreported vs Entrained

Particle-level mineral processing simulator and browser dashboard built with **Python + FastAPI + NumPy/Pandas/SciPy** and **HTML/CSS/JavaScript + Chart.js**.

## Overview

The simulator tracks a synthetic iron-bearing feed population (hematite + quartz across `hematite-rich`, `quartz-rich`, and `blend` ore domains) through two separation stages:

1. **Stage 1 — Coarse Magnetic Separator (`backend/magnetic_separator.py`)**:
   Implements the conceptual force balance:
   `F_net = F_magnetic - F_drag - F_gravity_component - F_centrifugal_component`
   and maps the normalized net force to a capture probability curve with configurable separator sharpness.
2. **Stage 2 — Reverse Cationic Flotation Bank (`backend/flotation_model.py`)**:
   Models **true flotation** (Project 3-style first-order kinetics depending on size and liberation) and **fine-particle entrainment** (water-recovery-driven carryover adapted from HZDR apatite entrainment curves) as separate components.
   - **Stream Convention**: Froth product = `Flotation Tailings` (quartz/gangue rejected; entrained or misreported hematite carried to froth is counted as tailings loss). Underflow/sink = `Final Concentrate` (depressed hematite; never counted as loss).
3. **Mutually Exclusive Loss Attribution (`backend/loss_attribution.py`)**:
   Assigns exactly one primary loss label to every iron-bearing particle reporting to `Magnetic Tailings` or `Flotation Tailings`:
   - `Unliberated`: Iron-bearing composite/locked particles (`0 < hematite_fraction < liberated_threshold`)
   - `Misreported`: Liberated hematite reporting to `Magnetic Tailings` or floated via true flotation
   - `Entrained`: Fine liberated hematite carried into `Flotation Tailings` froth with water recovery
4. **Grind-Size Scenario (`P80 −20%`) & Sensitivity Sweeps (`backend/scenarios.py`)**:
   Compares baseline vs `0.80 × baseline P80` using a documented differential comminution size transformation and mass- and iron-conserving composite liberation split, plus sensitivity sweeps for magnetic sharpness, flotation water recovery, and liberation degree.

## Quickstart

```bash
cd project6_tailings_loss_attribution
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Run Tests

```bash
cd project6_tailings_loss_attribution
pytest -v
```

## Calibration & Synthetic Data Disclosure

- All generated feed records are explicitly tagged `data_origin = "synthetic"`.
- Separator geometry, magnetic field strength/gradient, slurry velocity, mineral susceptibilities, partition sharpness, flotation water recovery, and liberation thresholds are **uncalibrated prototype assumptions**.
- The entrainment size-decay curve is adapted from **HZDR apatite data** (not iron-ore data) and must be recalibrated with iron-ore tests and plant MLA/automated-mineralogy data prior to operational use.
