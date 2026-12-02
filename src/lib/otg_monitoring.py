"""Stage 33 science — monitoring consequence of zero-shot twin reuse.

Implements docs/method_amendments/OTG_MONITORING_FROZEN_SPEC.md.
"""

from __future__ import annotations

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

Q_PRIMARY = 0.99
Q_SECONDARY = 0.95
DERATE_PRIMARY = 0.05
DERATES_SECONDARY = (0.03, 0.10)
TAIL = 0.05


def _q(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q, method="linear"))


def _rates(y: np.ndarray, yhat: np.ndarray, thr: float, derate: float) -> float:
    shortfall = yhat - (1.0 - derate) * y
    return float(np.mean(shortfall > thr))


def run_science(root: Path) -> dict[str, Any]:
    dirs = within_uf_directions(root)
    preds = s06_predictions(root)
    met = s06_metrics(root)
    split = split_index(root)
    val = local_predictions(root, "artifacts/s04/S04_VALIDATION_PREDICTIONS.parquet")

    validations: dict[str, Any] = {}

    # V2: thresholds use VALIDATION rows only.
    v2_bad = 0
    for p, d in val.items():
        for dt in d["datetime_raw"]:
            if split.get((p, dt)) != "validation":
                v2_bad += 1
    validations["V2_threshold_rows_validation_only"] = {"passed": v2_bad == 0, "n_bad": v2_bad}

    own_q = {
        q: {p: _q(d["y_pred"] - d["y_true"], q) for p, d in val.items()} for q in (Q_PRIMARY, Q_SECONDARY)
    }

    rows: list[dict[str, Any]] = []
    v1_max = 0.0
    v3_max = 0.0
    for r in dirs:
        i, j = r["source_plant_id"], r["target_plant_id"]
        d = preds[(i, j)]
        y, yt, yl = d["y_true"], d["y_transfer"], d["y_local"]
        m = met[(i, j)]
        otg = mae(y, yt) - mae(y, yl)
        v1_max = max(
            v1_max,
            abs(mae(y, yt) - float(m["transfer_mae"])),
            abs(mae(y, yl) - float(m["local_same_rows_mae"])),
            abs(otg - float(r["otg_abs"])),
        )

        # S4: f_i calibrated on target j VALIDATION.
        vj = val[j]
        Xv, yv = panel_features(root, j, list(vj["datetime_raw"]))
        if np.max(np.abs(yv - vj["y_true"])) > TOL:
            raise ValueError(f"validation y mismatch for {j}")
        fi_on_vj = np.asarray(full_model(root, i).predict(Xv), float)

        rec: dict[str, Any] = {
            "group_id": r["group_id"],
            "source_plant_id": i,
            "target_plant_id": j,
            "n_rows": int(len(y)),
            "otg_abs": otg,
        }
        for qname, q in (("q99", Q_PRIMARY), ("q95", Q_SECONDARY)):
            thr_t, thr_l = own_q[q][i], own_q[q][j]
            thr_tc = _q(fi_on_vj - vj["y_true"], q)
            rec[f"thr_transfer_{qname}"] = thr_t
            rec[f"thr_local_{qname}"] = thr_l
            rec[f"thr_transfer_targetcal_{qname}"] = thr_tc
            far_t, far_l = _rates(y, yt, thr_t, 0.0), _rates(y, yl, thr_l, 0.0)
            far_tc = _rates(y, yt, thr_tc, 0.0)
            rec[f"far_transfer_{qname}"] = far_t
            rec[f"far_local_{qname}"] = far_l
            rec[f"dfar_{qname}"] = far_t - far_l
            rec[f"dfar_targetcal_{qname}"] = far_tc - far_l
            a_t = (yt - y) > thr_t
            a_l = (yl - y) > thr_l
            rec[f"disagreement_{qname}"] = float(np.mean(a_t != a_l))
            for dr in (DERATE_PRIMARY, *DERATES_SECONDARY):
                tag = f"{int(round(dr * 100))}"
                tpr_t, tpr_l = _rates(y, yt, thr_t, dr), _rates(y, yl, thr_l, dr)
                tpr_tc = _rates(y, yt, thr_tc, dr)
                rec[f"tpr{tag}_transfer_{qname}"] = tpr_t
                rec[f"tpr{tag}_local_{qname}"] = tpr_l
                rec[f"dtpr{tag}_{qname}"] = tpr_t - tpr_l
                rec[f"dtpr{tag}_targetcal_{qname}"] = tpr_tc - tpr_l
            # V3: zero derate gives TPR == FAR
            v3_max = max(v3_max, abs(_rates(y, yt, thr_t, 0.0) - far_t), abs(_rates(y, yl, thr_l, 0.0) - far_l))
        rows.append(rec)

    validations["V1_otg_reconstruction"] = {"passed": v1_max <= TOL, "max_abs": v1_max}
    validations["V3_zero_derate_tpr_equals_far"] = {"passed": v3_max == 0.0, "max_abs": v3_max}
    rates_ok = all(
        0.0 <= v <= 1.0 for rec in rows for k, v in rec.items() if k.startswith(("far_", "tpr")) and isinstance(v, float)
    )
    n_t = len({r["target_plant_id"] for r in rows})
    validations["V4_counts_and_ranges"] = {"passed": rates_ok and len(rows) == 35 and n_t == 13, "n_directions": len(rows), "n_targets": n_t}

    primary = {
        "M1_dfar_q99": estimate(rows, "dfar_q99"),
        "M2_dtpr5_q99": estimate(rows, "dtpr5_q99"),
    }
    secondary = {
        "S1_dtpr3_q99": estimate(rows, "dtpr3_q99"),
        "S1_dtpr10_q99": estimate(rows, "dtpr10_q99"),
        "S2_dfar_q95": estimate(rows, "dfar_q95"),
        "S2_dtpr5_q95": estimate(rows, "dtpr5_q95"),
        "S3_disagreement_q99": estimate(rows, "disagreement_q99"),
        "S4_dfar_targetcal_q99": estimate(rows, "dfar_targetcal_q99"),
        "S4_dtpr5_targetcal_q99": estimate(rows, "dtpr5_targetcal_q99"),
        "S5_n_dfar_q99_gt_0p05": int(sum(r["dfar_q99"] > TAIL for r in rows)),
        "S5_n_dtpr5_q99_lt_minus_0p05": int(sum(r["dtpr5_q99"] < -TAIL for r in rows)),
    }
    levels = {
        name: estimate(rows, f)
        for name, f in (
            ("far_transfer_q99", "far_transfer_q99"),
            ("far_local_q99", "far_local_q99"),
            ("tpr5_transfer_q99", "tpr5_transfer_q99"),
            ("tpr5_local_q99", "tpr5_local_q99"),
        )
    }

    def verdict(est: dict[str, Any], up: str, down: str, none: str) -> str:
        ci = est["ci"]
        if ci["ci_low"] > 0:
            return up
        if ci["ci_high"] < 0:
            return down
        return none

    interpretation = {
        "M1": verdict(primary["M1_dfar_q99"], "reuse_raises_false_alarms", "reuse_lowers_false_alarms", "no_fleet_level_change_detected"),
        "M2": verdict(primary["M2_dtpr5_q99"], "reuse_detects_more_injected_derates", "reuse_detects_fewer_injected_derates", "no_fleet_level_change_detected"),
    }
    return {
        "spec": "docs/method_amendments/OTG_MONITORING_FROZEN_SPEC.md",
        "primary": primary,
        "secondary": secondary,
        "levels": levels,
        "interpretation": interpretation,
        "validations": validations,
        "directional_rows": rows,
    }
