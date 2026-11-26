"""Mutually exclusive tailings loss attribution, KPIs, mass balance, and heatmap."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.config import LIBERATION_CLASSES, LiberationConfig, SIZE_BINS
from backend.liberation_model import compute_p80_um


def assign_loss_labels(
    df: pd.DataFrame, lib_cfg: LiberationConfig
) -> pd.DataFrame:
    """Assign exactly one mutually exclusive primary loss label per particle.

    Rules:
    - Final Concentrate -> "None (Concentrate)"
    - Tailings particle with hematite_fraction == 0 -> "Non-Iron Gangue"
    - Tailings particle with 0 < hematite_fraction < liberated_hematite_min -> "Unliberated"
      (covers iron-bearing composites and trace-iron quartz-rich particles so all
       tailings iron mass is accounted for without gaps)
    - Tailings particle with hematite_fraction >= liberated_hematite_min:
      - In Magnetic Tailings -> "Misreported"
      - In Flotation Tailings via entrainment -> "Entrained"
      - In Flotation Tailings via true flotation -> "Misreported"
    """
    out = df.copy()
    final_stream = out["final_stream"].to_numpy()
    h_frac = out["hematite_fraction"].to_numpy(dtype=float)
    via_entrain = out["froth_via_entrainment"].to_numpy(dtype=bool)

    in_tailings = (final_stream == "Magnetic Tailings") | (
        final_stream == "Flotation Tailings"
    )
    in_flot_tail = final_stream == "Flotation Tailings"
    is_liberated_hem = h_frac >= lib_cfg.liberated_hematite_min
    has_iron = h_frac > 0.0

    labels = np.full(len(out), "None (Concentrate)", dtype=object)

    # Non-iron gangue in tailings
    labels[in_tailings & (~has_iron)] = "Non-Iron Gangue"

    # Unliberated iron-bearing particles in tailings
    labels[in_tailings & has_iron & (~is_liberated_hem)] = "Unliberated"

    # Liberated hematite in tailings: Entrained (flotation froth entrainment) vs Misreported
    labels[in_flot_tail & is_liberated_hem & via_entrain] = "Entrained"
    labels[in_flot_tail & is_liberated_hem & (~via_entrain)] = "Misreported"
    labels[
        (final_stream == "Magnetic Tailings") & is_liberated_hem
    ] = "Misreported"

    out["primary_loss_label"] = labels

    # Preserve secondary diagnostic flags without altering exclusive primary label
    out["is_tailings_iron_bearing"] = in_tailings & has_iron
    out["secondary_diagnostic_flag"] = np.select(
        [
            ~in_tailings,
            ~has_iron,
            (final_stream == "Magnetic Tailings") & is_liberated_hem,
            in_flot_tail & is_liberated_hem & via_entrain,
            in_flot_tail & is_liberated_hem & (~via_entrain),
            (final_stream == "Magnetic Tailings") & (~is_liberated_hem),
            in_flot_tail & (~is_liberated_hem),
        ],
        [
            "Recovered to Final Concentrate",
            "Pure Quartz Gangue in Tailings",
            "Coarse/Fine Liberated Hematite Lost in Magnetic Tailings",
            "Fine Liberated Hematite Entrained to Froth Tailings",
            "Liberated Hematite Misreported via True Flotation",
            "Composite/Locked Iron Lost in Magnetic Tailings",
            "Composite/Locked Iron Floated to Flotation Tailings",
        ],
        default="Other",
    )
    return out


def _stream_metrics(sub: pd.DataFrame) -> Dict[str, float]:
    total_mass = float(sub["particle_mass_mg"].sum())
    iron_mass = float(sub["iron_mass_mg"].sum())
    return {
        "particle_count": int(len(sub)),
        "total_mass_mg": round(total_mass, 6),
        "iron_mass_mg": round(iron_mass, 6),
        "iron_grade_pct": round((100.0 * iron_mass / total_mass) if total_mass > 0 else 0.0, 4),
    }


def compute_summary_and_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute stream mass balances, closure errors, KPIs, and size-by-liberation loss map."""
    feed_metrics = _stream_metrics(df)
    mag_conc = df[df["mag_stage_stream"] == "Magnetic Concentrate"]
    mag_tail = df[df["mag_stage_stream"] == "Magnetic Tailings"]
    final_conc = df[df["final_stream"] == "Final Concentrate"]
    flot_tail = df[df["final_stream"] == "Flotation Tailings"]
    all_tail = df[df["final_stream"].isin(["Magnetic Tailings", "Flotation Tailings"])]

    streams = {
        "feed": feed_metrics,
        "magnetic_concentrate": _stream_metrics(mag_conc),
        "magnetic_tailings": _stream_metrics(mag_tail),
        "flotation_concentrate": _stream_metrics(final_conc),
        "flotation_tailings": _stream_metrics(flot_tail),
        "total_tailings": _stream_metrics(all_tail),
    }

    feed_mass = float(df["particle_mass_mg"].sum())
    feed_iron = float(df["iron_mass_mg"].sum())
    tail_mass = float(all_tail["particle_mass_mg"].sum())
    tail_iron = float(all_tail["iron_mass_mg"].sum())
    conc_mass = float(final_conc["particle_mass_mg"].sum())
    conc_iron = float(final_conc["iron_mass_mg"].sum())

    # Mass & iron balance closure checks
    stage1_mass_err = feed_mass - (
        float(mag_conc["particle_mass_mg"].sum()) + float(mag_tail["particle_mass_mg"].sum())
    )
    stage1_iron_err = feed_iron - (
        float(mag_conc["iron_mass_mg"].sum()) + float(mag_tail["iron_mass_mg"].sum())
    )
    stage2_mass_err = float(mag_conc["particle_mass_mg"].sum()) - (
        conc_mass + float(flot_tail["particle_mass_mg"].sum())
    )
    stage2_iron_err = float(mag_conc["iron_mass_mg"].sum()) - (
        conc_iron + float(flot_tail["iron_mass_mg"].sum())
    )
    overall_mass_err = feed_mass - (conc_mass + tail_mass)
    overall_iron_err = feed_iron - (conc_iron + tail_iron)

    # Mechanism iron losses
    mechanisms = {}
    mech_names = ["Unliberated", "Misreported", "Entrained"]
    mech_sum_iron = 0.0
    for mech in mech_names:
        sub = all_tail[all_tail["primary_loss_label"] == mech]
        m_iron = float(sub["iron_mass_mg"].sum())
        m_mass = float(sub["particle_mass_mg"].sum())
        mech_sum_iron += m_iron
        mechanisms[mech] = {
            "particle_count": int(len(sub)),
            "particle_mass_mg": round(m_mass, 6),
            "iron_mass_mg": round(m_iron, 6),
            "loss_pct_of_feed": round((100.0 * m_iron / feed_iron) if feed_iron > 0 else 0.0, 4),
            "share_of_tailings_pct": round((100.0 * m_iron / tail_iron) if tail_iron > 0 else 0.0, 4),
        }

    mechanism_closure_err = tail_iron - mech_sum_iron

    # Overall KPIs
    total_iron_loss_pct = (100.0 * tail_iron / feed_iron) if feed_iron > 0 else 0.0
    iron_recovery_pct = (100.0 * (feed_iron - tail_iron) / feed_iron) if feed_iron > 0 else 0.0
    feed_p80 = compute_p80_um(
        df["particle_size_um"].to_numpy(dtype=float),
        df["particle_mass_mg"].to_numpy(dtype=float),
    )
    liberated_iron = float(
        df[df["liberation_class"] == "Liberated hematite"]["iron_mass_mg"].sum()
    )
    liberated_mass = float(
        df[df["liberation_class"] == "Liberated hematite"]["particle_mass_mg"].sum()
    )

    kpis = {
        "feed_iron_mass_mg": round(feed_iron, 6),
        "tailings_iron_mass_mg": round(tail_iron, 6),
        "concentrate_iron_mass_mg": round(conc_iron, 6),
        "total_iron_loss_pct": round(total_iron_loss_pct, 4),
        "iron_recovery_pct": round(iron_recovery_pct, 4),
        "feed_p80_um": round(feed_p80, 3),
        "liberated_hematite_mass_pct": round(
            (100.0 * liberated_mass / feed_mass) if feed_mass > 0 else 0.0, 4
        ),
        "liberated_iron_share_pct": round(
            (100.0 * liberated_iron / feed_iron) if feed_iron > 0 else 0.0, 4
        ),
    }

    mass_balance = {
        "stage1_mass_closure_error_mg": float(stage1_mass_err),
        "stage1_iron_closure_error_mg": float(stage1_iron_err),
        "stage2_mass_closure_error_mg": float(stage2_mass_err),
        "stage2_iron_closure_error_mg": float(stage2_iron_err),
        "overall_mass_closure_error_mg": float(overall_mass_err),
        "overall_iron_closure_error_mg": float(overall_iron_err),
        "mechanism_iron_closure_error_mg": float(mechanism_closure_err),
    }

    # Size-by-liberation loss matrix (heatmap data)
    heatmap_cells: List[Dict[str, Any]] = []
    top_hotspot = None
    max_cell_iron = -1.0

    for size_label, _, _ in SIZE_BINS:
        for lib_cls in LIBERATION_CLASSES:
            cell_tail = all_tail[
                (all_tail["size_bin"] == size_label)
                & (all_tail["liberation_class"] == lib_cls)
            ]
            cell_feed = df[
                (df["size_bin"] == size_label)
                & (df["liberation_class"] == lib_cls)
            ]
            lost_iron = float(cell_tail["iron_mass_mg"].sum())
            feed_cell_iron = float(cell_feed["iron_mass_mg"].sum())

            # Mechanism breakdown inside cell
            cell_mechs = {
                m: round(
                    float(
                        cell_tail[cell_tail["primary_loss_label"] == m]["iron_mass_mg"].sum()
                    ),
                    6,
                )
                for m in mech_names
            }

            cell_obj = {
                "size_bin": size_label,
                "liberation_class": lib_cls,
                "feed_iron_mass_mg": round(feed_cell_iron, 6),
                "lost_iron_mass_mg": round(lost_iron, 6),
                "lost_pct_of_feed_iron": round(
                    (100.0 * lost_iron / feed_iron) if feed_iron > 0 else 0.0, 4
                ),
                "lost_pct_of_tailings_iron": round(
                    (100.0 * lost_iron / tail_iron) if tail_iron > 0 else 0.0, 4
                ),
                "tailings_particle_count": int(len(cell_tail)),
                "mechanisms": cell_mechs,
            }
            heatmap_cells.append(cell_obj)
            if lost_iron > max_cell_iron:
                max_cell_iron = lost_iron
                top_hotspot = cell_obj

    # Size-bin marginal totals & Liberation-class marginal totals
    size_totals = []
    for size_label, _, _ in SIZE_BINS:
        sub = all_tail[all_tail["size_bin"] == size_label]
        lost_i = float(sub["iron_mass_mg"].sum())
        size_totals.append(
            {
                "size_bin": size_label,
                "lost_iron_mass_mg": round(lost_i, 6),
                "share_of_tailings_pct": round(
                    (100.0 * lost_i / tail_iron) if tail_iron > 0 else 0.0, 4
                ),
            }
        )

    lib_totals = []
    for lib_cls in LIBERATION_CLASSES:
        sub = all_tail[all_tail["liberation_class"] == lib_cls]
        lost_i = float(sub["iron_mass_mg"].sum())
        lib_totals.append(
            {
                "liberation_class": lib_cls,
                "lost_iron_mass_mg": round(lost_i, 6),
                "share_of_tailings_pct": round(
                    (100.0 * lost_i / tail_iron) if tail_iron > 0 else 0.0, 4
                ),
            }
        )

    return {
        "kpis": kpis,
        "streams": streams,
        "mechanisms": mechanisms,
        "mass_balance": mass_balance,
        "heatmap": {
            "size_bins": [b[0] for b in SIZE_BINS],
            "liberation_classes": LIBERATION_CLASSES,
            "cells": heatmap_cells,
            "max_cell_iron_mg": round(max(max_cell_iron, 0.0), 6),
            "top_hotspot": top_hotspot,
            "size_totals": size_totals,
            "liberation_totals": lib_totals,
        },
    }
