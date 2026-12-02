"""Stage 35 science — within-plant noise reference for RQ2 asymmetry.

Implements docs/method_amendments/RQ2_NULL_FROZEN_SPEC.md. Uses the persisted
S12_P1 half models; only the B-half support engines are new.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.io import read_csv
from src.lib.s12_p1_null import (
    build_engine,
    chrono_halves,
    interleave_halves,
    load_scope,
    load_tables,
    predict_mae,
    score_support,
)
from src.lib.strengthening_common import TOL, flag

SCHEMES = ("chrono", "interleaved")
ALPHA = 0.05


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binom_tail(k: int, n: int, p: float) -> float:
    return float(sum(math.comb(n, x) * p**x * (1 - p) ** (n - x) for x in range(k, n + 1)))


def _p95(vals: list[float]) -> float:
    return float(np.quantile(np.asarray(vals, float), 0.95, method="linear"))


def run_science(root: Path, sot: dict[str, Any]) -> dict[str, Any]:
    plants, _members = load_scope(root)
    feat_by, y_map, splits = load_tables(root, plants)
    committed = {r["plant_id"]: r for r in read_csv(root / "artifacts/s12/p1/S12_P1_PLACEBO_PLANT_SUMMARY.csv")}
    hashes = sot["artifacts"].get("s12_p1", {})

    v1_max, v2_bad, v3_bad, v3_checked = 0.0, 0, 0, 0
    placebo_rows: list[dict[str, Any]] = []
    for pid in plants:
        train, test = splits[pid]["train"], splits[pid]["test"]
        a_c, b_c = chrono_halves(train)
        a_i, b_i, _ = interleave_halves(train)
        halves = {"chrono": (a_c, b_c), "interleaved": (a_i, b_i)}
        rec: dict[str, Any] = {"plant_id": pid}
        for s in SCHEMES:
            c = committed.get(pid, {})
            if not flag(c.get(f"computable_{s}")):
                rec[f"computable_{s}"] = False
                continue
            pa = root / f"artifacts/s12/p1/models/{pid}/{s}_A.joblib"
            pb = root / f"artifacts/s12/p1/models/{pid}/{s}_B.joblib"
            for path in (pa, pb):
                key = path.relative_to(root).as_posix()
                if key in hashes:
                    v3_checked += 1
                    if _sha(path) != hashes[key]["sha256"]:
                        v3_bad += 1
            f_a, f_b = joblib.load(pa), joblib.load(pb)
            a_dts, b_dts = halves[s]
            if set(a_dts) & set(test) or set(b_dts) & set(test) or not set(b_dts) <= set(train):
                v2_bad += 1
            eng_a = build_engine(pid, a_dts, feat_by)
            eng_b = build_engine(pid, b_dts, feat_by)
            sup_a = [dt for dt, _d, _t, ok in score_support(eng_a, pid, test, feat_by) if ok]
            sup_b = [dt for dt, _d, _t, ok in score_support(eng_b, pid, test, feat_by) if ok]
            _ma, _mb, g_ab, _ = predict_mae(f_a, f_b, pid, sup_a, feat_by, y_map)
            mb2, ma2, g_ba, _ = predict_mae(f_b, f_a, pid, sup_b, feat_by, y_map)
            if g_ab is None or g_ba is None:
                rec[f"computable_{s}"] = False
                continue
            v1_max = max(v1_max, abs(g_ab - float(c[f"otg_placebo_{s}"])))
            rec.update(
                {
                    f"computable_{s}": True,
                    f"g_ab_{s}": g_ab,
                    f"g_ba_{s}": g_ba,
                    f"asym_{s}": abs(g_ab - g_ba),
                    f"n_supported_a_{s}": len(sup_a),
                    f"n_supported_b_{s}": len(sup_b),
                }
            )
        placebo_rows.append(rec)

    # Observed half-history asymmetry, within-UF pairs.
    states = {r["id"]: r["brazil_federative_unit"] for r in read_csv(root / "data/raw/br_pvgen/BR-PVGen_metadata.csv")}
    half = {
        (r["source_plant_id"], r["target_plant_id"]): float(r["otg_abs"])
        for r in read_csv(root / "artifacts/s12/p1/S12_P1_OTG_HALF_DIRECTIONAL.csv")
        if flag(r["computable"]) and states[r["source_plant_id"]] == states[r["target_plant_id"]]
    }
    full = {
        (r["plant_a"], r["plant_b"]): float(r["asymmetry_abs"])
        for r in read_csv(root / "artifacts/s31_same_state_twins/S31_ASYMMETRY_SAME_STATE.csv")
        if flag(r["asymmetry_computable"])
    }
    pairs = []
    for (a, b), v in sorted(half.items()):
        if a < b and (b, a) in half:
            pairs.append(
                {
                    "plant_a": a,
                    "plant_b": b,
                    "state": states[a],
                    "asym_half": abs(v - half[(b, a)]),
                    "asym_full_train": full.get((a, b), full.get((b, a))),
                }
            )
    n = len(pairs)
    primary, secondary = {}, {}
    for s in SCHEMES:
        vals = [r[f"asym_{s}"] for r in placebo_rows if r.get(f"computable_{s}")]
        thr = _p95(vals)
        k = sum(p["asym_half"] > thr for p in pairs)
        k_full = sum(p["asym_full_train"] is not None and p["asym_full_train"] > thr for p in pairs)
        primary[s] = {
            "n_placebo_plants": len(vals),
            "placebo_p95": thr,
            "placebo_max": float(max(vals)),
            "n_pairs": n,
            "k_exceeding": int(k),
            "expected_under_null": ALPHA * n,
            "binomial_upper_tail": _binom_tail(int(k), n, ALPHA),
            "pairs_exceeding": [f"{p['plant_a']}/{p['plant_b']}" for p in pairs if p["asym_half"] > thr],
        }
        secondary[s] = {
            "S1_k_exceeding_full_train": int(k_full),
            "S2_placebo_median": float(np.median(vals)),
        }
    secondary["S2_median_asym_half"] = float(np.median([p["asym_half"] for p in pairs])) if pairs else None

    exceeds = [primary[s]["k_exceeding"] > primary[s]["expected_under_null"] for s in SCHEMES]
    clear = all(primary[s]["binomial_upper_tail"] < ALPHA for s in SCHEMES)
    interpretation = (
        "some_pairs_more_asymmetric_than_within_plant_noise"
        if all(exceeds) and clear
        else "typical_asymmetry_not_distinguishable_from_within_plant_noise"
    )
    return {
        "spec": "docs/method_amendments/RQ2_NULL_FROZEN_SPEC.md",
        "primary": primary,
        "secondary": secondary,
        "interpretation": interpretation,
        "interpretation_rule_note": "'clearly above' operationalized as k above expectation in both schemes with binomial upper tail < 0.05 in both",
        "validations": {
            "V1_g_ab_reconstruction": {"passed": v1_max <= TOL, "max_abs": v1_max},
            "V2_b_support_train_only": {"passed": v2_bad == 0, "n_bad": v2_bad},
            "V3_half_model_hashes": {"passed": v3_bad == 0 and v3_checked > 0, "n_checked": v3_checked, "n_bad": v3_bad},
        },
        "placebo_rows": placebo_rows,
        "pairs": pairs,
    }
