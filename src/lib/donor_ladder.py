"""Stage 36 science — donor ladder: same datasheet or same place?

Implements docs/method_amendments/DONOR_LADDER_FROZEN_SPEC.md. Every donor is
scored zero-shot on the full eligible TEST rows of each target.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pyarrow.parquet as pq

from config.protocol import CS4, FAM_SPLINE
from src.io import read_csv
from src.lib.models import SPLINE_GRID, _fit_select
from src.lib.robustness_struct import build_engine, score_support
from src.lib.rq3_science import _feat_index, _load_panel, _norm_dt, _splits_from_table
from src.lib.same_state_twins import _cluster_ci
from src.lib.strengthening_common import TOL, flag, full_model, local_predictions, mae, panel_features

RUNGS = ("TS", "TO", "NS", "NO", "POOL", "CAL", "CAL_OFFSET")


def _meta(root: Path) -> dict[str, dict[str, str]]:
    return {r["id"]: r for r in read_csv(root / "data/raw/br_pvgen/BR-PVGen_metadata.csv")}


def _group_of(root: Path) -> dict[str, str]:
    return {r["plant_id"]: r["group_id"] for r in read_csv(root / "artifacts/twins/members.csv")}


def _fit_controls(root: Path, controls: list[str]) -> tuple[dict[str, Any], dict[str, Any], dict, dict]:
    """Refit NS control models exactly as S11 R8 (own split, SPLINE_GRID, own VALIDATION)."""
    table = _load_panel(root / "artifacts/p02c/P02C_PLANT_PANEL.parquet", controls)
    feat_by, y_map = _feat_index(table)
    splits = _splits_from_table(table, controls)
    models, engines = {}, {}
    q = float(CS4["q"])
    for pid in controls:
        tr, va = splits[pid]["train"], splits[pid]["validation"]
        engines[pid] = build_engine(pid, tr, feat_by, q)
        Xtr = [feat_by[(pid, d)] for d in tr if (pid, d) in feat_by and (pid, d) in y_map]
        ytr = [y_map[(pid, d)] for d in tr if (pid, d) in feat_by and (pid, d) in y_map]
        Xva = [feat_by[(pid, d)] for d in va if (pid, d) in feat_by and (pid, d) in y_map]
        yva = [y_map[(pid, d)] for d in va if (pid, d) in feat_by and (pid, d) in y_map]
        if len(Xtr) < 8 or len(Xva) < 4:
            models[pid] = None
            continue
        _p, _m, est, _c = _fit_select(FAM_SPLINE, SPLINE_GRID, np.vstack(Xtr), np.array(ytr), np.vstack(Xva), np.array(yva))
        models[pid] = est
    return models, engines, feat_by, y_map


def _validate_controls(root: Path, models, engines, targets: list[str], states: dict[str, str]) -> dict[str, Any]:
    comps = [
        r
        for r in read_csv(root / "artifacts/s11/S11_A2_R8_COMPARISONS.csv")
        if flag(r["computable"])
        and r["target_id"] in targets
        and states[r["twin_source_id"]] == states[r["target_id"]]
        and r["control_id"] in models
    ]
    tgt_table = _load_panel(root / "artifacts/p02c/P02C_PLANT_PANEL.parquet", targets)
    feat_t, _ = _feat_index(tgt_table)
    idx = pq.read_table(root / "artifacts/s04/S04_ANALYTIC_INDEX.parquet").to_pydict()
    test_by: dict[str, list[str]] = defaultdict(list)
    for p, d, s in zip(idx["plant_id"], idx["datetime_raw"], idx["split"]):
        if s == "test":
            test_by[p].append(_norm_dt(d))
    masks = pq.read_table(root / "artifacts/s05/S05_SUPPORT_MASKS.parquet").to_pydict()
    twin_sup: dict[tuple[str, str], set[str]] = defaultdict(set)
    for s_, t_, rid, d, ok, sup in zip(
        masks["source_plant_id"], masks["target_plant_id"], masks["rule_id"], masks["datetime_raw"], masks["computable"], masks["supported"]
    ):
        if rid == CS4["id"] and ok and sup:
            twin_sup[(s_, t_)].add(_norm_dt(d))
    pred = pq.read_table(root / "artifacts/s06/S06_CROSS_PLANT_PREDICTIONS.parquet").to_pydict()
    trip = {}
    for k in range(len(pred["datetime_raw"])):
        if pred["model_family"][k] == FAM_SPLINE:
            trip[(pred["source_plant_id"][k], pred["target_plant_id"][k], _norm_dt(pred["datetime_raw"][k]))] = (
                pred["y_true"][k],
                pred["y_pred_local"][k],
            )
    mx, n = 0.0, 0
    for r in comps:
        t, src, c = r["target_id"], r["twin_source_id"], r["control_id"]
        inter = sorted(twin_sup[(src, t)] & score_support(engines[c], t, test_by[t], feat_t))
        yt, yl, yc = [], [], []
        for d in inter:
            if (src, t, d) not in trip or (t, d) not in feat_t:
                continue
            a, b = trip[(src, t, d)]
            yt.append(a)
            yl.append(b)
            yc.append(float(models[c].predict(feat_t[(t, d)].reshape(1, -1))[0]))
        yt_ = np.array(yt)
        val = mae(yt_, np.array(yc)) - mae(yt_, np.array(yl))
        mx = max(mx, abs(val - float(r["control_otg_common_rows"])))
        n += 1
    return {"passed": mx <= TOL and n > 0, "max_abs": mx, "n_cells": n}


def _affine(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    x = np.column_stack([np.ones(y.size), p])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(coef[0]), float(coef[1])


def _contrast(per_target: dict[str, dict[str, float]], a: str, b: str) -> dict[str, Any]:
    vals = {t: v[a] - v[b] for t, v in per_target.items() if a in v and b in v}
    ci = _cluster_ci(vals) if vals else None
    return {"rung_a": a, "rung_b": b, "point": ci["point"] if ci else None, "ci": ci, "n_targets": len(vals), "targets": sorted(vals)}


def _level(per_target: dict[str, dict[str, float]], a: str) -> dict[str, Any]:
    vals = {t: v[a] for t, v in per_target.items() if a in v}
    ci = _cluster_ci(vals) if vals else None
    return {"rung": a, "point": ci["point"] if ci else None, "ci": ci, "n_targets": len(vals)}


def run_science(root: Path, sot: dict[str, Any]) -> dict[str, Any]:
    meta = _meta(root)
    states = {p: m["brazil_federative_unit"] for p, m in meta.items()}
    group = _group_of(root)
    primary = list(sot["results"]["panel"]["primary_plants"])
    targets = sorted(p for p in primary if any(q != p and group.get(q) == group.get(p) and states[q] == states[p] for q in primary))
    elig = [
        r
        for r in read_csv(root / "artifacts/s11/S11_A2_R8_ELIGIBILITY.csv")
        if r["target_id"] in targets and flag(r["same_state"]) and not flag(r["is_nominal_twin"])
        and r["eligibility_status"] == "ELIGIBLE_STRUCTURALLY_EXECUTABLE"
    ]
    ns_by_target: dict[str, list[str]] = defaultdict(list)
    for r in elig:
        ns_by_target[r["target_id"]].append(r["control_id"])
    primary_ctrl = {r["target_id"]: r["control_id"] for r in elig if flag(r["is_primary_matched_control"])}
    controls = sorted({c for v in ns_by_target.values() for c in v})
    ctrl_models, ctrl_engines, _fb, _ym = _fit_controls(root, controls)

    test = local_predictions(root, "artifacts/s04/S04_LOCAL_TEST_PREDICTIONS.parquet")
    valp = local_predictions(root, "artifacts/s04/S04_VALIDATION_PREDICTIONS.parquet")
    local_metrics = {r["plant_id"]: float(r["test_mae"]) for r in read_csv(root / "artifacts/s04/S04_LOCAL_METRICS.csv") if r["model_family"] == FAM_SPLINE}
    s34 = {
        (r["source_plant_id"], r["target_plant_id"]): float(r["otg_full"])
        for r in read_csv(root / "artifacts/s34_otg_full_row/S34_DIRECTIONAL.csv")
        if r["model_family"] == FAM_SPLINE
    }

    v1 = v2 = 0.0
    v5_bad = 0
    rows: list[dict[str, Any]] = []
    per_target: dict[str, dict[str, float]] = {}
    for j in targets:
        dts = list(test[j]["datetime_raw"])
        X, y = panel_features(root, j, dts)
        if np.max(np.abs(y - test[j]["y_true"])) > TOL:
            raise ValueError(f"y mismatch {j}")
        yl = test[j]["y_pred"]
        loc = mae(y, yl)
        v1 = max(v1, abs(loc - local_metrics[j]))
        Xv, yv = panel_features(root, j, list(valp[j]["datetime_raw"]))

        donors: dict[str, list[tuple[str, Any]]] = defaultdict(list)
        for d in primary:
            if d == j:
                continue
            same_key = group.get(d) is not None and group.get(d) == group.get(j)
            same_uf = states[d] == states[j]
            if same_key and same_uf:
                donors["TS"].append((d, full_model(root, d)))
            elif same_key:
                donors["TO"].append((d, full_model(root, d)))
            elif not same_uf:
                donors["NO"].append((d, full_model(root, d)))
        for c in ns_by_target.get(j, []):
            if ctrl_models.get(c) is not None:
                donors["NS"].append((c, ctrl_models[c]))
        donors["POOL"].append(("pool_bal", joblib.load(root / f"artifacts/s12/p8/models/plant_balanced/{j}.joblib")))
        donors["POOL_ROW"].append(("pool_row", joblib.load(root / f"artifacts/s12/p8/models/row_pooled/{j}.joblib")))

        rung_vals: dict[str, list[float]] = defaultdict(list)
        for rung, lst in donors.items():
            for name, est in lst:
                if name == j:
                    v5_bad += 1
                pred = np.asarray(est.predict(X), float)
                otg = mae(y, pred) - loc
                rows.append({"target_plant_id": j, "target_state": states[j], "rung": rung, "donor": name, "n_rows": len(y), "otg": otg})
                rung_vals[rung].append(otg)
                if rung == "TS":
                    v2 = max(v2, abs(otg - s34[(name, j)]))
                    pv = np.asarray(est.predict(Xv), float)
                    a, b = _affine(yv, pv)
                    off = float(np.mean(yv - pv))
                    for tag, p2 in (("CAL", a + b * pred), ("CAL_OFFSET", pred + off)):
                        o2 = mae(y, p2) - loc
                        rows.append({"target_plant_id": j, "target_state": states[j], "rung": tag, "donor": name, "n_rows": len(y), "otg": o2})
                        rung_vals[tag].append(o2)
                if rung == "NS" and primary_ctrl.get(j) == name:
                    rung_vals["NS_PRIMARY"].append(otg)
        per_target[j] = {k: float(np.mean(v)) for k, v in rung_vals.items()}

    v3 = _validate_controls(root, ctrl_models, ctrl_engines, targets, states)

    # V4: pooled models on supported rows reproduce committed P8 values.
    p8 = [r for r in read_csv(root / "artifacts/s12/p8/S12_P8_DIRECTIONAL.csv") if flag(r["computable"]) and states[r["source_plant_id"]] == states[r["target_plant_id"]]]
    pred6 = pq.read_table(root / "artifacts/s06/S06_CROSS_PLANT_PREDICTIONS.parquet").to_pydict()
    sup_rows: dict[tuple[str, str], list[int]] = defaultdict(list)
    for k in range(len(pred6["datetime_raw"])):
        if pred6["model_family"][k] == FAM_SPLINE:
            sup_rows[(pred6["source_plant_id"][k], pred6["target_plant_id"][k])].append(k)
    v4 = 0.0
    for r in p8:
        ks = sup_rows[(r["source_plant_id"], r["target_plant_id"])]
        dts = [pred6["datetime_raw"][k] for k in ks]
        Xs, ys = panel_features(root, r["target_plant_id"], dts)
        yl = np.array([pred6["y_pred_local"][k] for k in ks])
        est = joblib.load(root / f"artifacts/s12/p8/models/plant_balanced/{r['target_plant_id']}.joblib")
        o = mae(ys, np.asarray(est.predict(Xs), float)) - mae(ys, yl)
        v4 = max(v4, abs(o - float(r["otg_pool_bal"])))
    leak = sot["results"]["s12_p8"]["leakage"]

    primary_est = {
        "L1_TO_minus_TS": _contrast(per_target, "TO", "TS"),
        "L2_NS_minus_TS": _contrast(per_target, "NS", "TS"),
        "L3_NS_minus_TO": _contrast(per_target, "NS", "TO"),
        "L4_POOL_minus_TS": _contrast(per_target, "POOL", "TS"),
        "L5_POOL": _level(per_target, "POOL"),
    }
    all_rungs = ("TS", "TO", "NS", "NO", "POOL", "CAL", "CAL_OFFSET")
    full_targets = sorted(t for t, v in per_target.items() if all(r in v for r in all_rungs))
    secondary = {
        "levels": {r: _level(per_target, r) for r in (*all_rungs, "POOL_ROW", "NS_PRIMARY")},
        "NO_minus_TO": _contrast(per_target, "NO", "TO"),
        "NO_minus_NS": _contrast(per_target, "NO", "NS"),
        "CAL_minus_TS": _contrast(per_target, "CAL", "TS"),
        "L2_primary_control_only": _contrast(per_target, "NS_PRIMARY", "TS"),
        "L4_row_pooled": _contrast(per_target, "POOL_ROW", "TS"),
        "L5_row_pooled": _level(per_target, "POOL_ROW"),
        "ordering_all_rungs": {
            "targets": full_targets,
            "means": {r: float(np.mean([per_target[t][r] for t in full_targets])) for r in all_rungs} if full_targets else {},
        },
    }

    def verdict(c: dict[str, Any]) -> str:
        ci = c["ci"]
        if ci is None:
            return "not_estimable"
        if ci["ci_low"] > 0:
            return "positive"
        if ci["ci_high"] < 0:
            return "negative"
        return "not_distinguishable"

    return {
        "spec": "docs/method_amendments/DONOR_LADDER_FROZEN_SPEC.md",
        "post_result_analysis": True,
        "targets": targets,
        "donor_counts": {r: int(sum(1 for x in rows if x["rung"] == r)) for r in sorted({x["rung"] for x in rows})},
        "primary": primary_est,
        "verdicts": {k: verdict(v) for k, v in primary_est.items()},
        "secondary": secondary,
        "per_target": per_target,
        "validations": {
            "V1_local_full_mae": {"passed": v1 <= TOL, "max_abs": v1},
            "V2_TS_matches_stage34": {"passed": v2 <= 1e-12, "max_abs": v2},
            "V3_control_refit_reproduces_R8": v3,
            "V4_pool_reproduces_P8": {"passed": v4 <= TOL and len(p8) == 35, "max_abs": v4, "n_directions": len(p8)},
            "V5_no_self_donor_no_leakage": {
                "passed": v5_bad == 0 and not leak["target_in_train"] and not leak["target_in_val"],
                "n_self": v5_bad,
            },
        },
        "rows": rows,
    }
