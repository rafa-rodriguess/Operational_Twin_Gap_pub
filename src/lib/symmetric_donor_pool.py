"""Stage 37 science — symmetric non-twin donor pool and donor-specific quality.

Implements docs/method_amendments/SYMMETRIC_DONOR_POOL_FROZEN_SPEC.md.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from config.protocol import FAM_SPLINE, FEATURES_SIX_CORE
from src.io import read_csv
from src.lib.donor_ladder import _fit_controls, _group_of, _validate_controls
from src.lib.same_state_twins import _cluster_ci
from src.lib.strengthening_common import TOL, flag, local_predictions, mae, panel_features
from src.lib.rq3_science import _feat_index, _load_panel, _splits_from_table

DONORS = ("PS_001", "PS_005", "PS_007", "PS_008", "PS_009", "PS_010", "PS_011", "PS_012", "PS_013", "PS_036", "PS_037", "PS_038")
GO_CONTROLS = ("PS_005", "PS_012")
STC_LO, STC_HI, FLAG_DEV = 900.0, 1100.0, 0.25
KEY_FIELDS = (
    "is_panel_bifacial", "nominal_power_mw", "number_of_panels", "panel_area_mm2",
    "panel_bifaciality_coefficient", "panel_efficiency_percentage", "panel_temperature_coefficient", "structure_type",
)


def _spearman(x: list[float], y: list[float]) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def _norm_check(root: Path, plant: str, train_dts: list[str]) -> dict[str, Any]:
    X, y = panel_features(root, plant, train_dts)
    poa = X[:, list(FEATURES_SIX_CORE).index("poa_irradiance_wm2")]
    sel = (poa >= STC_LO) & (poa <= STC_HI)
    return {
        "plant_id": plant,
        "n_train": int(len(y)),
        "n_near_stc": int(sel.sum()),
        "median_y_near_stc": float(np.median(y[sel])) if sel.any() else None,
        "p99_y": float(np.quantile(y, 0.99, method="linear")),
    }


def run_science(root: Path, sot: dict[str, Any]) -> dict[str, Any]:
    meta = {r["id"]: r for r in read_csv(root / "data/raw/br_pvgen/BR-PVGen_metadata.csv")}
    states = {p: m["brazil_federative_unit"] for p, m in meta.items()}
    s36 = sot["results"]["donor_ladder"]
    targets = list(s36["targets"])
    primary = list(sot["results"]["panel"]["primary_plants"])

    models, engines, _fb, _ym = _fit_controls(root, list(DONORS))
    if any(models[d] is None for d in DONORS):
        raise ValueError("unfit donor")
    v1 = _validate_controls(root, models, engines, targets, states)

    v4_bad = 0
    for d in DONORS:
        for t in targets:
            if d == t or all(str(meta[d][k]).strip() == str(meta[t][k]).strip() for k in KEY_FIELDS):
                v4_bad += 1

    test = local_predictions(root, "artifacts/s04/S04_LOCAL_TEST_PREDICTIONS.parquet")
    local_metrics = {r["plant_id"]: float(r["test_mae"]) for r in read_csv(root / "artifacts/s04/S04_LOCAL_METRICS.csv") if r["model_family"] == FAM_SPLINE}
    s36_rows = {(r["target_plant_id"], r["donor"]): float(r["otg"]) for r in read_csv(root / "artifacts/s36_donor_ladder/S36_DONOR_ROWS.csv") if r["rung"] == "NS"}

    v2 = v3 = 0.0
    n_v3 = 0
    cells: list[dict[str, Any]] = []
    for j in targets:
        dts = list(test[j]["datetime_raw"])
        X, y = panel_features(root, j, dts)
        loc = mae(y, test[j]["y_pred"])
        v2 = max(v2, abs(loc - local_metrics[j]))
        for d in DONORS:
            otg = mae(y, np.asarray(models[d].predict(X), float)) - loc
            same = states[d] == states[j]
            cells.append({"target_plant_id": j, "target_state": states[j], "donor": d, "donor_state": states[d], "class": "NS" if same else "NO_prime", "otg": otg})
            if (j, d) in s36_rows:
                v3 = max(v3, abs(otg - s36_rows[(j, d)]))
                n_v3 += 1

    per_target: dict[str, dict[str, float]] = {}
    for j in targets:
        ns = [c["otg"] for c in cells if c["target_plant_id"] == j and c["class"] == "NS"]
        no = [c["otg"] for c in cells if c["target_plant_id"] == j and c["class"] == "NO_prime"]
        per_target[j] = {"NO_prime": float(np.mean(no))}
        if ns:
            per_target[j]["NS"] = float(np.mean(ns))
    diffs = {t: v["NS"] - v["NO_prime"] for t, v in per_target.items() if "NS" in v}
    p1 = _cluster_ci(diffs)

    donor_stats = []
    for d in DONORS:
        same = [c["otg"] for c in cells if c["donor"] == d and c["class"] == "NS"]
        other = [c["otg"] for c in cells if c["donor"] == d and c["class"] == "NO_prime"]
        donor_stats.append({
            "donor": d,
            "state": states[d],
            "n_same_uf_targets": len(same),
            "n_other_uf_targets": len(other),
            "mean_otg_same_uf": float(np.mean(same)) if same else None,
            "mean_otg_other_uf": float(np.mean(other)),
        })
    with_both = [r for r in donor_stats if r["mean_otg_same_uf"] is not None]
    rho = _spearman([r["mean_otg_other_uf"] for r in with_both], [r["mean_otg_same_uf"] for r in with_both])
    order = sorted(donor_stats, key=lambda r: -r["mean_otg_other_uf"])
    rank = {r["donor"]: k + 1 for k, r in enumerate(order)}
    p3 = {d: {"mean_otg_other_uf": next(r["mean_otg_other_uf"] for r in donor_stats if r["donor"] == d), "rank_worst_first": rank[d]} for d in GO_CONTROLS}

    # P4 normalization check on TRAIN rows.
    idx = pq.read_table(root / "artifacts/s04/S04_ANALYTIC_INDEX.parquet").to_pydict()
    train_primary: dict[str, list[str]] = defaultdict(list)
    for p, dt, s in zip(idx["plant_id"], idx["datetime_raw"], idx["split"]):
        if s == "train":
            train_primary[p].append(dt)
    ctable = _load_panel(root / "artifacts/p02c/P02C_PLANT_PANEL.parquet", list(DONORS))
    csplits = _splits_from_table(ctable, list(DONORS))
    norm = [_norm_check(root, p, train_primary[p]) for p in primary]
    norm += [_norm_check(root, d, csplits[d]["train"]) for d in DONORS]
    ref = float(np.median([r["median_y_near_stc"] for r in norm if r["median_y_near_stc"] is not None]))
    for r in norm:
        v = r["median_y_near_stc"]
        r["deviation_from_fleet_median"] = (v - ref) / ref if v is not None else None
        r["flagged"] = bool(v is not None and abs(v - ref) / ref > FLAG_DEV)

    def verdict(ci: dict[str, Any]) -> str:
        if ci["ci_low"] > 0:
            return "same_uf_non_twins_worse_with_same_pool"
        if ci["ci_high"] < 0:
            return "same_uf_non_twins_better_with_same_pool"
        return "no_place_effect_with_same_pool"

    return {
        "spec": "docs/method_amendments/SYMMETRIC_DONOR_POOL_FROZEN_SPEC.md",
        "donors": list(DONORS),
        "targets": targets,
        "primary": {
            "P1_NS_minus_NOprime": {**p1, "n_targets": len(diffs)},
            "P2_spearman_donor_consistency": rho,
            "P2_n_donors": len(with_both),
            "P3_go_controls": p3,
        },
        "levels": {
            "NS": _cluster_ci({t: v["NS"] for t, v in per_target.items() if "NS" in v}),
            "NO_prime": _cluster_ci({t: v["NO_prime"] for t, v in per_target.items()}),
        },
        "verdicts": {
            "P1": verdict(p1),
            "P2": "largely_donor_specific" if rho >= 0.5 else "not_consistent_across_target_sets",
            "P4_go_controls_flagged": {d: next(r["flagged"] for r in norm if r["plant_id"] == d) for d in GO_CONTROLS},
        },
        "secondary": {
            "P4_fleet_median_y_near_stc": ref,
            "P4_flagged_plants": [r["plant_id"] for r in norm if r["flagged"]],
        },
        "per_target": per_target,
        "validations": {
            "V1_control_refit_reproduces_R8": v1,
            "V2_local_full_mae": {"passed": v2 <= TOL, "max_abs": v2},
            "V3_matches_stage36": {"passed": v3 <= 1e-12 and n_v3 > 0, "max_abs": v3, "n_pairs": n_v3},
            "V4_no_target_or_twin_donor": {"passed": v4_bad == 0, "n_bad": v4_bad},
        },
        "cells": cells,
        "donor_stats": donor_stats,
        "normalization": norm,
    }
