"""Stage 32: within-UF reporting checks for the revised (same-state) estimands.

Filters scores that already exist; nothing is refit.

* HGB arm: the S06 HistGradientBoosting transfers (CS4, frozen inputs) restricted
  to the same within-UF directions as the primary SplineRidge estimand.
* RQ3 control dependence: S11 R8 per-(target, twin source, control) contrasts,
  restricted to within-UF twin sources and same-UF controls.
* Reporting facts: target/control attribute differences, supported test days,
  null-expected placebo exceedances, pooled-donor composition.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from config.protocol import CS4, FAM_HGB, FAM_SPLINE, PRIMARY_GROUP_IDS
from src.io import read_csv
from src.lib.same_state_twins import _cluster_ci

PRIMARY = set(PRIMARY_GROUP_IDS)
TOL = 1e-9
ATTRS = [
    "is_panel_bifacial",
    "nominal_power_mw",
    "number_of_panels",
    "panel_area_mm2",
    "panel_bifaciality_coefficient",
    "panel_efficiency_percentage",
    "panel_temperature_coefficient",
    "structure_type",
]


def _flag(v: Any) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes"}


def _dist(vals: list[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "min": float(a.min()),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "max": float(a.max()),
    }


def _states(root: Path) -> dict[str, str]:
    rows = read_csv(root / "data/raw/br_pvgen/BR-PVGen_metadata.csv")
    return {r["id"]: r["brazil_federative_unit"] for r in rows}


def _metadata(root: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(root / "data/raw/br_pvgen/BR-PVGen_metadata.csv")
    return {r["id"]: r for r in rows}


def _family_rows(s06: list[dict[str, str]], family: str, keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
    out = []
    for r in s06:
        if r["model_family"] != family or r["support_rule"] != CS4["id"] or r["group_id"] not in PRIMARY:
            continue
        if (r["source_plant_id"], r["target_plant_id"]) not in keys:
            continue
        out.append(
            {
                "group_id": r["group_id"],
                "source_plant_id": r["source_plant_id"],
                "target_plant_id": r["target_plant_id"],
                "otg_abs": float(r["transfer_mae"]) - float(r["local_same_rows_mae"]),
            }
        )
    return out


def _rq1(rows: list[dict[str, Any]]) -> tuple[float, dict[str, float]]:
    by_t: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_t[r["target_plant_id"]].append(r["otg_abs"])
    per_t = {t: float(np.mean(v)) for t, v in by_t.items()}
    return float(np.mean(list(per_t.values()))), per_t


def _rq2(rows: list[dict[str, Any]]) -> tuple[float | None, int]:
    d = {(r["source_plant_id"], r["target_plant_id"]): r["otg_abs"] for r in rows}
    by_p: dict[str, list[float]] = defaultdict(list)
    n = 0
    for (a, b), v in d.items():
        if a < b and (b, a) in d:
            asym = abs(v - d[(b, a)])
            by_p[a].append(asym)
            by_p[b].append(asym)
            n += 1
    if not by_p:
        return None, 0
    return float(np.mean([np.mean(v) for v in by_p.values()])), n


def hgb_arm(root: Path, sot: dict[str, Any]) -> dict[str, Any]:
    revised = sot["results"]["same_state_twins"]["revised"]
    same = read_csv(root / "artifacts/s31_same_state_twins/S31_DIRECTIONAL_SAME_STATE.csv")
    keys = {(r["source_plant_id"], r["target_plant_id"]) for r in same if _flag(r["computable"])}
    s06 = read_csv(root / "artifacts/s06/S06_TRANSFER_METRICS.csv")

    spline = _family_rows(s06, FAM_SPLINE, keys)
    sp_rq1, _ = _rq1(spline)
    sp_rq2, sp_pairs = _rq2(spline)
    recon_ok = (
        len(spline) == revised["n_computable_directional"]
        and abs(sp_rq1 - revised["rq1_plant_balanced"]) < TOL
        and abs(sp_rq2 - revised["rq2_plant_balanced_abs_asymmetry"]) < TOL
    )

    hgb = _family_rows(s06, FAM_HGB, keys)
    h_rq1, h_per_t = _rq1(hgb)
    h_rq2, h_pairs = _rq2(hgb)
    return {
        "reconstruction_spline": {
            "rq1": sp_rq1,
            "rq2": sp_rq2,
            "n_directional": len(spline),
            "n_pairs": sp_pairs,
            "matches_revised": bool(recon_ok),
        },
        "model_family": FAM_HGB,
        "support_rule": CS4["id"],
        "n_directional": len(hgb),
        "n_pairs": h_pairs,
        "rq1": h_rq1,
        "rq2": h_rq2,
        "rq1_cluster_ci": _cluster_ci(h_per_t),
        "otg_abs": _dist([r["otg_abs"] for r in hgb]),
        "n_targets": len(h_per_t),
    }


def rq3_control_dependence(root: Path, sot: dict[str, Any], states: dict[str, str]) -> dict[str, Any]:
    revised = sot["results"]["same_state_twins"]["revised"]
    targets = sorted(r["target_plant_id"] for r in revised["rq3_targets"])
    mapping = {r["target_plant_id"]: r["control_plant_id"] for r in read_csv(root / "artifacts/rq3/mapping.csv")}
    comps = read_csv(root / "artifacts/s11/S11_A2_R8_COMPARISONS.csv")

    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in comps:
        if not _flag(r["computable"]):
            continue
        t, src, c = r["target_id"], r["twin_source_id"], r["control_id"]
        if t not in targets or states.get(src) != states.get(t) or states.get(c) != states.get(t):
            continue
        cells[(t, c)].append(float(r["contrast_control_minus_twin"]))
    cell = {k: float(np.mean(v)) for k, v in cells.items()}

    controls_by_target: dict[str, list[str]] = defaultdict(list)
    for t, c in sorted(cell):
        controls_by_target[t].append(c)

    def fleet(choice: dict[str, str]) -> float | None:
        vals = [cell.get((t, choice[t])) for t in targets]
        if any(v is None for v in vals):
            return None
        return float(np.mean(vals))

    primary = fleet(mapping)
    recon_ok = primary is not None and abs(primary - revised["rq3_D_fleet"]) < TOL

    # State-shared assignments: one same-UF control serves every target of that UF.
    by_state_targets: dict[str, list[str]] = defaultdict(list)
    for t in targets:
        by_state_targets[states[t]].append(t)
    state_options: dict[str, list[str]] = {}
    for st, ts in by_state_targets.items():
        common = set(controls_by_target[ts[0]])
        for t in ts[1:]:
            common &= set(controls_by_target[t])
        state_options[st] = sorted(common)
    shared = []
    st_keys = sorted(state_options)
    for combo in product(*(state_options[s] for s in st_keys)):
        choice = {t: combo[st_keys.index(states[t])] for t in targets}
        val = fleet(choice)
        if val is not None:
            shared.append({"controls": dict(zip(st_keys, combo)), "fleet": val})
    shared_vals = [s["fleet"] for s in shared]

    # Leave-one-control-out over the equal-weight-within-target average of all admissible controls.
    all_controls = sorted({c for (_, c) in cell})
    loco = []
    for drop in all_controls:
        per_t = []
        ok = True
        for t in targets:
            vals = [cell[(t, c)] for c in controls_by_target[t] if c != drop]
            if not vals:
                ok = False
                break
            per_t.append(float(np.mean(vals)))
        loco.append({"dropped_control": drop, "estimable": ok, "fleet": float(np.mean(per_t)) if ok else None})
    loco_vals = [r["fleet"] for r in loco if r["estimable"]]
    equal_control = float(np.mean([np.mean([cell[(t, c)] for c in controls_by_target[t]]) for t in targets]))

    return {
        "twin_sources": "same_uf_only",
        "controls": "same_uf_only",
        "primary_reconstruction": {"fleet": primary, "matches_revised": bool(recon_ok)},
        "n_cells": len(cell),
        "controls_by_state": state_options,
        "state_shared": {
            "n_assignments": len(shared),
            "n_positive": int(sum(v > 0 for v in shared_vals)),
            **{k: v for k, v in _dist(shared_vals).items() if k != "n"},
        },
        "equal_control_within_target": equal_control,
        "leave_one_control_out": {
            "n_estimable": len(loco_vals),
            "n_positive": int(sum(v > 0 for v in loco_vals)),
            **{k: v for k, v in _dist(loco_vals).items() if k != "n"},
        },
        "loco_rows": loco,
        "cells": [{"target_plant_id": t, "control_plant_id": c, "delta": v} for (t, c), v in sorted(cell.items())],
    }


def control_differences(root: Path) -> list[dict[str, Any]]:
    md = _metadata(root)
    out = []
    seen = set()
    for r in read_csv(root / "artifacts/rq3/mapping.csv"):
        key = (r["target_group_id"], r["control_plant_id"])
        if key in seen:
            continue
        seen.add(key)
        t, c = md[r["target_plant_id"]], md[r["control_plant_id"]]
        diffs = [a for a in ATTRS if str(t[a]).strip() != str(c[a]).strip()]
        out.append(
            {
                "target_group_id": r["target_group_id"],
                "target_state": r["target_state"],
                "control_plant_id": r["control_plant_id"],
                "n_targets_served": sum(
                    1 for m in read_csv(root / "artifacts/rq3/mapping.csv") if m["control_plant_id"] == r["control_plant_id"]
                ),
                "differing_attributes": diffs,
                "target_values": {a: t[a] for a in diffs},
                "control_values": {a: c[a] for a in diffs},
            }
        )
    return out


def reporting_facts(root: Path, sot: dict[str, Any]) -> dict[str, Any]:
    same = [r for r in read_csv(root / "artifacts/s31_same_state_twins/S31_DIRECTIONAL_SAME_STATE.csv") if _flag(r["computable"])]
    days = [float(r["n_supported_days"]) for r in same]
    rows = [float(r["n_supported"]) for r in same]
    tp = sot["results"]["same_state_twins"]["revised"]["robustness"]["temporal_placebo"]
    n_half = int(tp["n_half_directional"])
    leak = sot["results"]["s12_p8"]["leakage"]
    return {
        "supported_test_days": _dist(days),
        "supported_test_rows": _dist(rows),
        "placebo_null_expected_exceedances": 0.05 * n_half,
        "placebo_n_half_directional": n_half,
        "pooled_donor_pool": {
            "donors_per_target": "all other primary plants (leave-target-out), across UFs",
            "n_primary_plants": len(sot["results"]["panel"]["primary_plants"]),
            "target_in_train": leak["target_in_train"],
            "target_in_val": leak["target_in_val"],
        },
    }


def run_science(root: Path, sot: dict[str, Any]) -> dict[str, Any]:
    states = _states(root)
    hgb = hgb_arm(root, sot)
    rq3 = rq3_control_dependence(root, sot, states)
    return {
        "hgb_same_state": hgb,
        "rq3_control_dependence_same_state": rq3,
        "rq3_control_differences": control_differences(root),
        "reporting": reporting_facts(root, sot),
    }
