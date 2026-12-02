"""Stage 34 science — OTG without the support restriction.

Implements docs/method_amendments/OTG_FULL_ROW_FROZEN_SPEC.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from config.protocol import FAM_HGB, FAM_SPLINE
from src.io import read_csv
from src.lib.strengthening_common import (
    TOL,
    estimate,
    full_model,
    local_predictions,
    mae,
    pair_asymmetry,
    panel_features,
    s06_metrics,
    s06_predictions,
)

MIN_OUT_ROWS = 30


def _score(root: Path, fam: str, directions: list[dict[str, str]], validate: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    test = local_predictions(root, "artifacts/s04/S04_LOCAL_TEST_PREDICTIONS.parquet", fam)
    preds = s06_predictions(root, fam)
    met = s06_metrics(root, fam)
    status = {(r["source_plant_id"], r["target_plant_id"]): r for r in read_csv(root / "artifacts/s06/S06_TRANSFER_STATUS.csv")}
    local_metrics = {
        (r["plant_id"], r["model_family"]): float(r["test_mae"]) for r in read_csv(root / "artifacts/s04/S04_LOCAL_METRICS.csv")
    }
    feat_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    v1 = v2 = v3 = 0.0
    v3_bad = 0
    rows = []
    for r in directions:
        i, j = r["source_plant_id"], r["target_plant_id"]
        tj = test[j]
        dts = list(tj["datetime_raw"])
        if j not in feat_cache:
            X, y = panel_features(root, j, dts)
            if np.max(np.abs(y - tj["y_true"])) > TOL:
                raise ValueError(f"test y mismatch {j}")
            feat_cache[j] = (X, y)
        X, y = feat_cache[j]
        yi = np.asarray(full_model(root, i, fam).predict(X), float)
        yl = tj["y_pred"]
        sup = preds.get((i, j))
        mask = np.zeros(len(dts), bool)
        if sup is not None:
            pos = {dt: k for k, dt in enumerate(dts)}
            mask[[pos[dt] for dt in sup["datetime_raw"]]] = True
        rec: dict[str, Any] = {
            "group_id": r["group_id"],
            "source_plant_id": i,
            "target_plant_id": j,
            "model_family": fam,
            "n_full": len(dts),
            "n_supported": int(mask.sum()),
            "n_unsupported": int((~mask).sum()),
            "transfer_mae_full": mae(y, yi),
            "local_mae_full": mae(y, yl),
        }
        rec["otg_full"] = rec["transfer_mae_full"] - rec["local_mae_full"]
        rec["otg_rel_full"] = rec["otg_full"] / rec["local_mae_full"]
        if rec["n_unsupported"] >= MIN_OUT_ROWS:
            rec["otg_out"] = mae(y[~mask], yi[~mask]) - mae(y[~mask], yl[~mask])
        else:
            rec["otg_out"] = None
        if mask.any():
            rec["otg_supported"] = mae(y[mask], yi[mask]) - mae(y[mask], yl[mask])
        else:
            rec["otg_supported"] = None
        if validate and sup is not None:
            m = met[(i, j)]
            v1 = max(v1, abs(mae(y[mask], yi[mask]) - float(m["transfer_mae"])), abs(mae(y[mask], yl[mask]) - float(m["local_same_rows_mae"])))
            v2 = max(v2, abs(rec["local_mae_full"] - local_metrics[(j, fam)]))
            st = status.get((i, j))
            if st is None or int(st["n_eligible_target_test"]) != len(dts):
                v3_bad += 1
        rows.append(rec)
    checks = {
        "V1_supported_reconstruction": {"passed": v1 <= TOL, "max_abs": v1},
        "V2_local_full_mae": {"passed": v2 <= TOL, "max_abs": v2},
        "V3_full_row_counts": {"passed": v3_bad == 0, "n_bad": v3_bad},
    }
    return rows, checks


def run_science(root: Path) -> dict[str, Any]:
    s31 = read_csv(root / "artifacts/s31_same_state_twins/S31_DIRECTIONAL_SAME_STATE.csv")
    computable = [r for r in s31 if str(r["computable"]).lower() == "true"]
    states = {r["id"]: r["brazil_federative_unit"] for r in read_csv(root / "data/raw/br_pvgen/BR-PVGen_metadata.csv")}
    done = {(r["source_plant_id"], r["target_plant_id"]) for r in computable}
    extra = [
        r
        for r in read_csv(root / "artifacts/s06/S06_TRANSFER_STATUS.csv")
        if states[r["source_plant_id"]] == states[r["target_plant_id"]]
        and (r["source_plant_id"], r["target_plant_id"]) not in done
    ]
    if len(computable) != 35 or len(extra) != 5:
        raise ValueError(f"unexpected direction counts {len(computable)}/{len(extra)}")

    rows, checks = _score(root, FAM_SPLINE, computable, validate=True)
    rq2_full, pairs = pair_asymmetry(rows, "otg_full")
    out_rows = [r for r in rows if r["otg_out"] is not None]
    rel = np.array([r["otg_rel_full"] for r in rows])

    rows40, _ = _score(root, FAM_SPLINE, extra, validate=False)
    hgb_rows, hgb_checks = _score(root, FAM_HGB, computable, validate=True)

    primary_rq1 = estimate(rows, "otg_supported")
    return {
        "spec": "docs/method_amendments/OTG_FULL_ROW_FROZEN_SPEC.md",
        "primary": {
            "F1_rq1_full": estimate(rows, "otg_full"),
            "F2_rq2_full": rq2_full,
            "F2_n_pairs": len(pairs),
            "F3_rq1_out": estimate(out_rows, "otg_out"),
            "F3_n_directions": len(out_rows),
            "rq1_supported_reconstructed": primary_rq1,
        },
        "secondary": {
            "S1_rq1_full_40_directions": estimate(rows + rows40, "otg_full"),
            "S2_otg_rel_full": {
                "median": float(np.median(rel)),
                "p75": float(np.quantile(rel, 0.75, method="linear")),
                "max": float(rel.max()),
            },
            "S3_hgb_rq1_full": estimate(hgb_rows, "otg_full"),
        },
        "coverage": {
            "median_unsupported_share": float(np.median([r["n_unsupported"] / r["n_full"] for r in rows])),
        },
        "validations": {**checks, **{f"HGB_{k}": v for k, v in hgb_checks.items()}},
        "directional_rows": rows + rows40 + hgb_rows,
        "pairs": pairs,
    }
