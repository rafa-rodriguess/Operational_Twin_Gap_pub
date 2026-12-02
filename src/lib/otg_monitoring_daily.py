"""Stage 38 science — daily-aggregated monitoring consequence of zero-shot twin reuse.

Implements docs/method_amendments/OTG_MONITORING_DAILY_FROZEN_SPEC.md.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.lib.strengthening_common import (
    TOL,
    estimate,
    full_model,
    local_predictions,
    mae,
    panel_features,
    s06_metrics,
    s06_predictions,
    split_index,
    within_uf_directions,
)

MIN_ROWS = 8
Q_PRIMARY, Q_SECONDARY = 0.95, 0.99
DERATES = (0.03, 0.05, 0.10)
TAIL = 0.10


def _days(dts) -> np.ndarray:
    return np.array([str(d)[:10] for d in dts], dtype=object)


def _daily(dts, y: np.ndarray, yhat: np.ndarray, derate: float = 0.0) -> np.ndarray:
    """Daily relative shortfall sum(yhat - y')/sum(yhat) over days with >= MIN_ROWS rows."""
    days = _days(dts)
    yy = (1.0 - derate) * y
    out = []
    for d in sorted(set(days)):
        m = days == d
        if m.sum() < MIN_ROWS:
            continue
        den = float(np.sum(yhat[m]))
        if den <= 0:
            continue
        out.append(float(np.sum(yhat[m] - yy[m])) / den)
    return np.asarray(out, float)


def _q(v: np.ndarray, q: float) -> float:
    return float(np.quantile(v, q, method="linear"))


def run_science(root: Path) -> dict[str, Any]:
    dirs = within_uf_directions(root)
    preds = s06_predictions(root)
    met = s06_metrics(root)
    split = split_index(root)
    val = local_predictions(root, "artifacts/s04/S04_VALIDATION_PREDICTIONS.parquet")

    v2_bad = sum(1 for p, d in val.items() for dt in d["datetime_raw"] if split.get((p, dt)) != "validation")
    own_daily = {p: _daily(d["datetime_raw"], d["y_true"], d["y_pred"]) for p, d in val.items()}
    own_q = {q: {p: _q(v, q) for p, v in own_daily.items()} for q in (Q_PRIMARY, Q_SECONDARY)}

    rows: list[dict[str, Any]] = []
    v1 = v3 = 0.0
    min_days = 10**9
    for r in dirs:
        i, j = r["source_plant_id"], r["target_plant_id"]
        d = preds[(i, j)]
        y, yt, yl, dts = d["y_true"], d["y_transfer"], d["y_local"], d["datetime_raw"]
        m = met[(i, j)]
        v1 = max(v1, abs(mae(y, yt) - float(m["transfer_mae"])), abs(mae(y, yl) - float(m["local_same_rows_mae"])))
        vj = val[j]
        Xv, yv = panel_features(root, j, list(vj["datetime_raw"]))
        if np.max(np.abs(yv - vj["y_true"])) > TOL:
            raise ValueError(f"validation y mismatch {j}")
        fi_vj = np.asarray(full_model(root, i).predict(Xv), float)
        tc_daily = _daily(vj["datetime_raw"], vj["y_true"], fi_vj)

        base_t = _daily(dts, y, yt)
        base_l = _daily(dts, y, yl)
        min_days = min(min_days, len(base_t))
        rec: dict[str, Any] = {"source_plant_id": i, "target_plant_id": j, "n_days": int(len(base_t))}
        for qn, q in (("q95", Q_PRIMARY), ("q99", Q_SECONDARY)):
            tt, tl, ttc = own_q[q][i], own_q[q][j], _q(tc_daily, q)
            far_t, far_l, far_tc = float(np.mean(base_t > tt)), float(np.mean(base_l > tl)), float(np.mean(base_t > ttc))
            rec.update({f"thr_t_{qn}": tt, f"thr_l_{qn}": tl, f"thr_tc_{qn}": ttc,
                        f"far_t_{qn}": far_t, f"far_l_{qn}": far_l, f"dfar_{qn}": far_t - far_l, f"dfar_tc_{qn}": far_tc - far_l})
            v3 = max(v3, abs(float(np.mean(_daily(dts, y, yt, 0.0) > tt)) - far_t), abs(float(np.mean(_daily(dts, y, yl, 0.0) > tl)) - far_l))
            for dr in DERATES:
                tag = str(int(round(dr * 100)))
                dt_ = _daily(dts, y, yt, dr)
                dl_ = _daily(dts, y, yl, dr)
                tpr_t, tpr_l, tpr_tc = float(np.mean(dt_ > tt)), float(np.mean(dl_ > tl)), float(np.mean(dt_ > ttc))
                rec.update({f"tpr{tag}_t_{qn}": tpr_t, f"tpr{tag}_l_{qn}": tpr_l, f"dtpr{tag}_{qn}": tpr_t - tpr_l, f"dtpr{tag}_tc_{qn}": tpr_tc - tpr_l})
        rows.append(rec)

    n_t = len({r["target_plant_id"] for r in rows})
    primary = {
        "D1_dfar_q95": estimate(rows, "dfar_q95"),
        "D2_dtpr5_q95": estimate(rows, "dtpr5_q95"),
        "D3_tpr5_local_q95": estimate(rows, "tpr5_l_q95"),
    }
    secondary = {
        **{f"tpr{t}_local_q95": estimate(rows, f"tpr{t}_l_q95") for t in ("3", "10")},
        **{f"tpr{t}_transfer_q95": estimate(rows, f"tpr{t}_t_q95") for t in ("3", "5", "10")},
        **{f"dtpr{t}_q95": estimate(rows, f"dtpr{t}_q95") for t in ("3", "10")},
        "far_local_q95": estimate(rows, "far_l_q95"),
        "far_transfer_q95": estimate(rows, "far_t_q95"),
        "dfar_q99": estimate(rows, "dfar_q99"),
        "dtpr5_q99": estimate(rows, "dtpr5_q99"),
        "dfar_targetcal_q95": estimate(rows, "dfar_tc_q95"),
        "dtpr5_targetcal_q95": estimate(rows, "dtpr5_tc_q95"),
        "n_dfar_gt_0p10": int(sum(r["dfar_q95"] > TAIL for r in rows)),
        "n_dtpr5_lt_minus_0p10": int(sum(r["dtpr5_q95"] < -TAIL for r in rows)),
        "median_days_per_direction": float(np.median([r["n_days"] for r in rows])),
    }

    def verdict(est: dict[str, Any], up: str, down: str) -> str:
        ci = est["ci"]
        if ci["ci_low"] > 0:
            return up
        if ci["ci_high"] < 0:
            return down
        return "no_fleet_level_change_detected"

    sens = primary["D3_tpr5_local_q95"]["point"]
    interp = {
        "D3": "daily_monitor_too_coarse_at_5pct" if sens < 0.5 else "detection_measurable_at_5pct",
        "D1": verdict(primary["D1_dfar_q95"], "reuse_raises_false_alarms", "reuse_lowers_false_alarms"),
        "D2": ("not_interpreted_monitor_too_coarse" if sens < 0.5
               else verdict(primary["D2_dtpr5_q95"], "reuse_detects_more", "reuse_detects_fewer")),
    }
    return {
        "spec": "docs/method_amendments/OTG_MONITORING_DAILY_FROZEN_SPEC.md",
        "primary": primary,
        "secondary": secondary,
        "interpretation": interp,
        "validations": {
            "V1_otg_reconstruction": {"passed": v1 <= TOL, "max_abs": v1},
            "V2_calibration_validation_only": {"passed": v2_bad == 0, "n_bad": v2_bad},
            "V3_zero_derate_tpr_equals_far": {"passed": v3 == 0.0, "max_abs": v3},
            "V4_counts": {"passed": len(rows) == 35 and n_t == 13 and min_days >= 1, "n_directions": len(rows), "n_targets": n_t, "min_days": int(min_days)},
        },
        "directional_rows": rows,
    }
