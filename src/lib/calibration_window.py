"""Stage 39 science — calibration window sensitivity and Spearman interval.

Implements docs/method_amendments/CALIBRATION_WINDOW_FROZEN_SPEC.md.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.io import read_csv
from src.lib.donor_ladder import _affine
from src.lib.same_state_twins import _cluster_ci
from src.lib.strengthening_common import full_model, local_predictions, mae, panel_features, split_index

KS = (1, 3, 7, 14)
K_SECONDARY = 30
B, SEED = 5000, 42


def _spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def _estimate(per_target: dict[str, float]) -> dict[str, Any]:
    ci = _cluster_ci(per_target)
    return {"point": ci["point"], "ci": ci, "n_targets": len(per_target)}


def run_science(root: Path) -> dict[str, Any]:
    rows36 = read_csv(root / "artifacts/s36_donor_ladder/S36_DONOR_ROWS.csv")
    ts = [(r["donor"], r["target_plant_id"], float(r["otg"])) for r in rows36 if r["rung"] == "TS"]
    cal36 = {(r["donor"], r["target_plant_id"]): float(r["otg"]) for r in rows36 if r["rung"] == "CAL"}
    targets = sorted({t for _, t, _ in ts})

    test = local_predictions(root, "artifacts/s04/S04_LOCAL_TEST_PREDICTIONS.parquet")
    val = local_predictions(root, "artifacts/s04/S04_VALIDATION_PREDICTIONS.parquet")
    split = split_index(root)

    cache: dict[str, Any] = {}
    v1 = 0.0
    v2_bad = 0
    out_rows: list[dict[str, Any]] = []
    for donor, j, ts_otg in ts:
        if j not in cache:
            dts_t = list(test[j]["datetime_raw"])
            Xt, yt = panel_features(root, j, dts_t)
            order = np.argsort(np.array([str(d) for d in val[j]["datetime_raw"]]))
            dts_v = [str(val[j]["datetime_raw"][k]) for k in order]
            Xv, yv = panel_features(root, j, dts_v)
            days_v = np.array([d[:10] for d in dts_v], dtype=object)
            uniq = list(dict.fromkeys(days_v))
            if max(dts_v) >= min(str(d) for d in dts_t) or any(split.get((j, d)) != "validation" for d in dts_v):
                v2_bad += 1
            cache[j] = (Xt, yt, mae(yt, test[j]["y_pred"]), Xv, yv, days_v, uniq)
        Xt, yt, loc, Xv, yv, days_v, uniq = cache[j]
        est = full_model(root, donor)
        pt, pv = np.asarray(est.predict(Xt), float), np.asarray(est.predict(Xv), float)
        rec: dict[str, Any] = {"donor": donor, "target_plant_id": j, "ts_otg": ts_otg, "n_val_days": len(uniq)}
        for k in (*KS, K_SECONDARY, "all"):
            if k == "all":
                m = np.ones(len(yv), bool)
            else:
                if len(uniq) < k:
                    continue
                m = np.isin(days_v, uniq[:k])
            a, b = _affine(yv[m], pv[m])
            c = float(np.mean(yv[m] - pv[m]))
            rec[f"aff_{k}"] = mae(yt, a + b * pt) - loc
            rec[f"off_{k}"] = mae(yt, pt + c) - loc
            rec[f"nrows_{k}"] = int(m.sum())
        v1 = max(v1, abs(rec["aff_all"] - cal36[(donor, j)]))
        out_rows.append(rec)

    def per_t(field: str, minus_ts: bool) -> dict[str, float]:
        acc: dict[str, list[float]] = defaultdict(list)
        for r in out_rows:
            if field in r:
                acc[r["target_plant_id"]].append(r[field] - (r["ts_otg"] if minus_ts else 0.0))
        return {t: float(np.mean(v)) for t, v in acc.items()}

    primary, secondary = {}, {}
    for k in KS:
        primary[f"C1_affine_k{k}"] = _estimate(per_t(f"aff_{k}", False))
        primary[f"C2_affine_minus_TS_k{k}"] = _estimate(per_t(f"aff_{k}", True))
        secondary[f"offset_C1_k{k}"] = _estimate(per_t(f"off_{k}", False))
        secondary[f"offset_C2_k{k}"] = _estimate(per_t(f"off_{k}", True))
    for k in (K_SECONDARY, "all"):
        secondary[f"affine_C1_k{k}"] = _estimate(per_t(f"aff_{k}", False))
        secondary[f"affine_C2_k{k}"] = _estimate(per_t(f"aff_{k}", True))
    kstar = next((k for k in KS if primary[f"C2_affine_minus_TS_k{k}"]["ci"]["ci_high"] < 0), None)

    # Spearman interval over the 12 stage-37 donors.
    ds = read_csv(root / "artifacts/s37_symmetric_donor_pool/S37_DONOR_STATS.csv")
    x = np.array([float(r["mean_otg_other_uf"]) for r in ds])
    y = np.array([float(r["mean_otg_same_uf"]) for r in ds])
    rho = _spearman(x, y)
    import json
    rho37 = float(json.loads((root / "artifacts/s37_symmetric_donor_pool/S37_SUMMARY.json").read_text())["primary"]["P2_spearman_donor_consistency"])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(B):
        idx = rng.integers(0, len(x), len(x))
        if len(set(idx)) < 3:
            continue
        draws.append(_spearman(x[idx], y[idx]))
    lo, hi = np.quantile(np.array(draws), [0.025, 0.975], method="linear")

    n_t_ok = all(primary[f"C1_affine_k{k}"]["n_targets"] == 13 for k in KS)
    return {
        "spec": "docs/method_amendments/CALIBRATION_WINDOW_FROZEN_SPEC.md",
        "primary": primary,
        "k_star": kstar,
        "interpretation": (f"{kstar}_days_suffice_to_improve_on_zero_shot_twin" if kstar
                           else "no_tested_window_significantly_improved_on_zero_shot_twin"),
        "secondary": secondary,
        "spearman": {"rho": rho, "ci_low": float(lo), "ci_high": float(hi), "n_donors": int(len(x)),
                     "n_boot_used": len(draws), "note": "indicative; donors share targets"},
        "validations": {
            "V1_k_all_reproduces_stage36_CAL": {"passed": v1 <= 1e-12, "max_abs": v1},
            "V2_calibration_rows_validation_before_test": {"passed": v2_bad == 0, "n_bad": v2_bad},
            "V3_spearman_point_matches_stage37": {"passed": abs(rho - rho37) <= 1e-12, "rho": rho, "rho_stage37": rho37},
            "V4_counts": {"passed": len(out_rows) == 40 and len(targets) == 13 and n_t_ok, "n_directions": len(out_rows), "n_targets": len(targets)},
        },
        "rows": out_rows,
    }
