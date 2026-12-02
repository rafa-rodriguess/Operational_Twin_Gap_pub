"""Stage 31: operational twins are exact datasheet matches in the same federative unit.

Historical technical groups stay untouched. This stage filters already scored
directional OTG and RQ3 source contrasts; it does not refit local models.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from config.protocol import (
    B_BOOT,
    CI_LEVEL,
    CS4,
    FAM_SPLINE,
    OPERATIONAL_TWIN_REVISION,
    OPERATIONAL_TWIN_REQUIRES_SAME_STATE,
    PRIMARY_GROUP_IDS,
)
from src.lib.figures import plant_balanced_mean_abs_asymmetry, plant_balanced_mean_otg
from src.lib.otg import _dist

PRIMARY = set(PRIMARY_GROUP_IDS)
TOL = 1e-9


def render_results_figure(
    root: Path,
    directions: list[dict[str, str]],
    targets: list[dict[str, Any]],
    output: Path,
    fleet_ci: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    members = _read_csv(root / "artifacts/twins/members.csv")
    states = state_of_members(members)
    palette = {"GO": "#0072B2", "MS": "#D55E00", "RJ": "#009E73", "SP": "#CC79A7"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75))

    rel = sorted(_f(row["otg_rel"]) for row in directions if _flag(row.get("otg_rel_defined")))
    y = np.arange(1, len(rel) + 1, dtype=float) / len(rel)
    ax1.step(rel, y, where="post", color="#0072B2", linewidth=1.5)
    p75 = float(np.quantile(np.array(rel), 0.75, method="linear"))
    ax1.axvline(p75, color="black", linestyle="--", linewidth=0.9)
    for state in sorted({states[row["target_plant_id"]] for row in directions}):
        vals = [
            _f(row["otg_rel"])
            for row in directions
            if _flag(row.get("otg_rel_defined")) and states[row["target_plant_id"]] == state
        ]
        ax1.plot(vals, np.full(len(vals), 0.02), "|", color=palette[state], markersize=5, label=state)
    ax1.set_xlabel("Relative OTG")
    ax1.set_ylabel("ECDF")
    ax1.set_ylim(0, 1.02)
    ax1.text(0.02, 0.94, "(a)", transform=ax1.transAxes)
    ax1.legend(frameon=False, fontsize=7, ncol=2, loc="lower right")

    ordered = sorted(targets, key=lambda row: (row["target_state"], row["target_plant_id"]))
    ypos = np.arange(len(ordered))
    vals = [float(row["delta_j"]) for row in ordered]
    colors = [palette[str(row["target_state"])] for row in ordered]
    ax2.axvspan(float(fleet_ci["ci_low"]), float(fleet_ci["ci_high"]), color="#999999", alpha=0.2)
    ax2.axvline(0.0, color="black", linewidth=0.8)
    ax2.axvline(float(fleet_ci["point"]), color="#E69F00", linestyle="--", linewidth=1.2)
    ax2.scatter(vals, ypos, c=colors, s=20, zorder=3)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([str(row["target_plant_id"]).replace("_", r"\_") for row in ordered], fontsize=7)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Twin advantage $\Delta_j$")
    ax2.text(0.02, 0.94, "(b)", transform=ax2.transAxes)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def render_paper_figures(
    root: Path,
    directions: list[dict[str, str]],
    targets: list[dict[str, Any]],
    revised: dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle

    output_dir.mkdir(parents=True, exist_ok=True)
    members = _read_csv(root / "artifacts/twins/members.csv")
    states = state_of_members(members)
    palette = {"GO": "#0072B2", "MS": "#D55E00", "RJ": "#009E73", "SP": "#CC79A7"}
    state_order = {"RJ": 0, "GO": 1, "MS": 2, "SP": 3}

    # Figure 1: the same-state relative-OTG distribution and temporal-placebo reference.
    rel = sorted(_f(row["otg_rel"]) for row in directions if _flag(row.get("otg_rel_defined")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.55, 2.50))
    y = np.arange(1, len(rel) + 1, dtype=float) / len(rel)
    ax1.step(rel, y, where="post", color="#0072B2", linewidth=1.55)
    robustness = revised["robustness"]["temporal_placebo"]
    ax1.axvline(float(revised["otg_rel"]["p75"]), color="black", linestyle="--", linewidth=0.9)
    ax1.set_xlabel("Relative OTG", fontsize=8)
    ax1.set_ylabel("ECDF", fontsize=8)
    ax1.set_ylim(0, 1.02)
    ax1.tick_params(labelsize=7)
    ax1.text(0.03, 0.92, "(a)", transform=ax1.transAxes, fontsize=8)
    half_rows = [
        row
        for row in _read_csv(root / "artifacts/s12/p1/S12_P1_OTG_HALF_DIRECTIONAL.csv")
        if _flag(row.get("computable"))
        and row.get("group_id") in PRIMARY
        and states.get(row.get("source_plant_id", "")) == states.get(row.get("target_plant_id", ""))
    ]
    half = sorted(_f(row["otg_abs"]) for row in half_rows)
    half_y = np.arange(1, len(half) + 1, dtype=float) / len(half)
    ax2.step(half, half_y, where="post", color="#0072B2", linewidth=1.55)
    ax2.axvline(float(robustness["p95_chrono"]), color="#D55E00", linestyle="--", linewidth=0.9, label="Chron.")
    ax2.axvline(float(robustness["p95_interleaved"]), color="#009E73", linestyle=":", linewidth=1.0, label="Interl.")
    ax2.set_xlabel("Absolute OTG (half-history)", fontsize=8)
    ax2.set_ylim(0, 1.02)
    ax2.tick_params(axis="y", labelleft=False, labelsize=7)
    ax2.tick_params(axis="x", labelsize=7)
    ax2.text(0.03, 0.92, "(b)", transform=ax2.transAxes, fontsize=8)
    ax2.legend(frameon=False, fontsize=6.3, loc="lower right")
    fig.tight_layout(pad=0.4)
    fig1 = output_dir / "figure_01_relative_otg.pdf"
    fig.savefig(fig1, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: one compact transfer matrix per state, with a common scale.
    plants = sorted(
        {row["source_plant_id"] for row in directions} | {row["target_plant_id"] for row in directions},
        key=lambda pid: (state_order.get(states[pid], 99), pid),
    )
    plants_by_state = {
        state: [pid for pid in plants if states[pid] == state]
        for state in state_order
        if any(states[pid] == state for pid in plants)
    }
    gself_rows = _read_csv(root / "artifacts/s04/S04_GSELF_SUMMARY.csv")
    gself = {
        row["plant_id"]: _f(row["gself_mean_signed"])
        for row in gself_rows
        if row.get("model_family") == FAM_SPLINE and row.get("plant_id") in plants
    }
    finite = np.array([_f(row["otg_abs"]) for row in directions], dtype=float)
    bound = max(abs(float(np.min(finite))), abs(float(np.max(finite))), 0.01)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
    fig = plt.figure(figsize=(7.1, 3.05))
    outer = fig.add_gridspec(
        1,
        len(plants_by_state),
        width_ratios=[len(group) for group in plants_by_state.values()],
        wspace=0.42,
    )
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    matrix_axes = []
    strip_axes = []
    im = None
    max_n = max(len(group) for group in plants_by_state.values())
    for panel, (state, group) in enumerate(plants_by_state.items()):
        n = len(group)
        nested = outer[panel].subgridspec(
            3,
            1,
            height_ratios=[max_n - n + 0.05, n, 0.72],
            hspace=0.12,
        )
        spacer = fig.add_subplot(nested[0])
        spacer.axis("off")
        axm = fig.add_subplot(nested[1])
        axg = fig.add_subplot(nested[2], sharex=axm)
        local_idx = {pid: i for i, pid in enumerate(group)}
        matrix = np.full((n, n), np.nan)
        for row in directions:
            src, tgt = row["source_plant_id"], row["target_plant_id"]
            if src in local_idx and tgt in local_idx:
                matrix[local_idx[src], local_idx[tgt]] = _f(row["otg_abs"])
        im = axm.imshow(matrix, cmap=cmap, norm=norm, aspect="equal")
        axm.set_title(state, fontsize=8.5, pad=2)
        axm.set_yticks(range(n))
        axm.set_yticklabels(group, fontsize=6.6)
        axm.set_xticks(range(n))
        axm.tick_params(axis="x", labelbottom=False, length=2)
        axm.tick_params(axis="y", length=2)
        if panel == 0:
            axm.set_ylabel("Source", fontsize=8)
        if "PS_048" in local_idx:
            row_idx = local_idx["PS_048"]
            axm.add_patch(
                Rectangle(
                    (-0.5, row_idx - 0.5),
                    n,
                    1,
                    fill=False,
                    edgecolor="#555555",
                    linestyle="--",
                    linewidth=1.0,
                )
            )
        if "PS_045" in local_idx and "PS_047" in local_idx:
            for src, tgt in (("PS_045", "PS_047"), ("PS_047", "PS_045")):
                axm.add_patch(
                    Rectangle(
                        (local_idx[tgt] - 0.5, local_idx[src] - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="#E69F00",
                        linewidth=1.4,
                    )
                )
        gstrip = np.array([[gself.get(pid, np.nan) for pid in group]])
        axg.imshow(gstrip, cmap=cmap, norm=norm, aspect="auto")
        axg.set_yticks([0])
        axg.set_yticklabels([r"$G_{\rm self}$"] if panel == 0 else [""], fontsize=7)
        axg.set_xticks(range(n))
        axg.set_xticklabels(group, rotation=90, fontsize=6.6)
        axg.tick_params(axis="x", length=2)
        axg.tick_params(axis="y", length=0)
        matrix_axes.append(axm)
        strip_axes.append(axg)
    assert im is not None
    cbar = fig.colorbar(im, ax=matrix_axes + strip_axes, fraction=0.022, pad=0.015)
    cbar.set_label("MAE difference", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig2 = output_dir / "figure_02_otg_gself_strip.pdf"
    fig.savefig(fig2, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: target-level twin advantage and target-cluster fleet interval.
    ordered = sorted(
        targets,
        key=lambda row: (state_order.get(str(row["target_state"]), 99), row["target_plant_id"]),
    )
    fig, ax = plt.subplots(figsize=(3.55, 2.65))
    ypos = np.arange(len(ordered))
    ci = revised["rq3_cluster_ci"]
    ax.axvspan(float(ci["ci_low"]), float(ci["ci_high"]), color="#999999", alpha=0.2)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.axvline(float(ci["point"]), color="#E69F00", linestyle="--", linewidth=1.2)
    ax.scatter(
        [float(row["delta_j"]) for row in ordered],
        ypos,
        c=[palette[str(row["target_state"])] for row in ordered],
        s=26,
        zorder=3,
    )
    ax.set_yticks(ypos)
    ax.set_yticklabels(
        [f"{row['target_plant_id']} ({row['target_state']})" for row in ordered], fontsize=7.2
    )
    ax.invert_yaxis()
    ax.set_xlabel(r"Twin advantage $\Delta_j$", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(pad=0.4)
    fig3 = output_dir / "figure_03_rq3.pdf"
    fig.savefig(fig3, bbox_inches="tight")
    plt.close(fig)
    return [fig1, fig2, fig3]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes"}


def _f(value: Any) -> float:
    return float(value)


def state_of_members(rows: list[dict[str, str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in rows:
        pid = (row.get("plant_id") or "").strip()
        state = (row.get("brazil_federative_unit") or "").strip()
        if pid:
            out[pid] = state
    return out


def _primary_directional(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row.get("group_id") in PRIMARY
        and row.get("model_family") == FAM_SPLINE
        and row.get("support_rule") == CS4["id"]
        and _flag(row.get("computable"))
    ]


def _same_state_direction(row: dict[str, str], states: dict[str, str]) -> bool:
    src = states.get(row["source_plant_id"], "")
    tgt = states.get(row["target_plant_id"], "")
    return bool(src) and src == tgt


def _same_state_pair(row: dict[str, str], states: dict[str, str]) -> bool:
    a = states.get(row["plant_a"], "")
    b = states.get(row["plant_b"], "")
    return bool(a) and a == b


def plant_balanced_from(rows: list[dict[str, str]]) -> float | None:
    if not rows:
        return None
    return float(plant_balanced_mean_otg(rows, PRIMARY))


def asymmetry_balanced_from(rows: list[dict[str, str]]) -> float | None:
    kept = [row for row in rows if _flag(row.get("asymmetry_computable"))]
    if not kept:
        return None
    return float(plant_balanced_mean_abs_asymmetry(kept, PRIMARY))


def _cluster_ci(values_by_unit: dict[str, float], seed: int = 42) -> dict[str, Any]:
    units = sorted(values_by_unit)
    vals = np.array([values_by_unit[u] for u in units], dtype=float)
    point = float(vals.mean()) if vals.size else None
    if vals.size == 0:
        return {"point": None, "ci_low": None, "ci_high": None, "n_units": 0, "excludes_zero": None}
    rng = np.random.default_rng(seed)
    draws = np.empty(B_BOOT, dtype=float)
    n = vals.size
    for i in range(B_BOOT):
        draws[i] = float(vals[rng.integers(0, n, size=n)].mean())
    alpha = 1.0 - CI_LEVEL
    lo, hi = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0], method="linear")
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_units": int(n),
        "n_boot": B_BOOT,
        "ci_level": CI_LEVEL,
        "method": "TARGET_CLUSTER_PERCENTILE",
        "seed": seed,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _per_target_otg(rows: list[dict[str, str]]) -> dict[str, float]:
    bucket: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        bucket[row["target_plant_id"]].append(_f(row["otg_abs"]))
    return {tgt: float(sum(vals) / len(vals)) for tgt, vals in bucket.items()}


def _source_spread(rows: list[dict[str, str]]) -> dict[str, Any]:
    bucket: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        bucket[row["target_plant_id"]].append(_f(row["otg_abs"]))
    spreads = {
        target: float(max(values) - min(values))
        for target, values in bucket.items()
        if len(values) >= 2
    }
    if not spreads:
        return {"n_targets": 0, "median": None, "max": None, "max_target": None}
    max_target = max(spreads, key=spreads.get)
    return {
        "n_targets": len(spreads),
        "median": float(np.median(list(spreads.values()))),
        "max": spreads[max_target],
        "max_target": max_target,
        "by_target": spreads,
    }


def _leave_one_plant(rows: list[dict[str, str]], baseline: float) -> dict[str, Any]:
    plants = sorted({row["source_plant_id"] for row in rows} | {row["target_plant_id"] for row in rows})
    reps = []
    for plant in plants:
        kept = [row for row in rows if row["source_plant_id"] != plant and row["target_plant_id"] != plant]
        value = plant_balanced_from(kept)
        if value is None:
            continue
        reps.append({"plant_id": plant, "plant_balanced_otg": value, "same_sign": bool(value * baseline > 0.0)})
    values = [r["plant_balanced_otg"] for r in reps]
    return {
        "n": len(reps),
        "min": float(min(values)) if values else None,
        "max": float(max(values)) if values else None,
        "n_same_sign": sum(1 for r in reps if r["same_sign"]),
        "replicates": reps,
    }


def _rq3_targets(source_rows: list[dict[str, str]], states: dict[str, str], same_state_only: bool) -> list[dict[str, Any]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in source_rows:
        if not _flag(row.get("computable")):
            continue
        tgt = row["target_plant_id"]
        src = row["twin_source_plant_id"]
        if same_state_only and states.get(src) != states.get(tgt):
            continue
        grouped[tgt].append(_f(row["delta"]))
    out = []
    for tgt in sorted(grouped):
        vals = grouped[tgt]
        out.append(
            {
                "target_plant_id": tgt,
                "target_state": states.get(tgt),
                "n_sources": len(vals),
                "delta_j": float(sum(vals) / len(vals)),
            }
        )
    return out


def _fleet(targets: list[dict[str, Any]]) -> float | None:
    if not targets:
        return None
    return float(sum(float(r["delta_j"]) for r in targets) / len(targets))


def _by_state(rows: list[dict[str, str]], states: dict[str, str]) -> list[dict[str, Any]]:
    by_state: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_state[states[row["target_plant_id"]]].append(row)
    out = []
    for state in sorted(by_state):
        subset = by_state[state]
        out.append(
            {
                "state": state,
                "n_directional": len(subset),
                "n_targets": len({row["target_plant_id"] for row in subset}),
                "plant_balanced_otg": plant_balanced_from(subset),
            }
        )
    return out


def _plant_balanced_field(rows: list[dict[str, Any]], field: str) -> float | None:
    by_target: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value in (None, ""):
            continue
        by_target[str(row["target_plant_id"])].append(float(value))
    if not by_target:
        return None
    return float(np.mean([np.mean(values) for values in by_target.values()]))


def _plant_balanced_pair_field(rows: list[dict[str, Any]], field: str) -> float | None:
    by_plant: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value in (None, ""):
            continue
        val = float(value)
        by_plant[str(row["plant_a"])].append(val)
        by_plant[str(row["plant_b"])].append(val)
    if not by_plant:
        return None
    return float(np.mean([np.mean(values) for values in by_plant.values()]))


def _spearman_cluster(
    rows: list[dict[str, Any]],
    x_field: str,
    y_field: str,
    *,
    seed: int,
) -> dict[str, Any]:
    from scipy.stats import spearmanr

    clean = [
        row
        for row in rows
        if row.get(x_field) not in (None, "") and row.get(y_field) not in (None, "")
    ]
    rho = float(spearmanr(
        [float(row[x_field]) for row in clean],
        [float(row[y_field]) for row in clean],
    ).statistic)
    by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in clean:
        by_target[str(row["target_plant_id"])].append(row)
    targets = sorted(by_target)
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(B_BOOT):
        sampled = rng.choice(targets, size=len(targets), replace=True)
        boot = [row for target in sampled for row in by_target[str(target)]]
        value = float(spearmanr(
            [float(row[x_field]) for row in boot],
            [float(row[y_field]) for row in boot],
        ).statistic)
        if np.isfinite(value):
            draws.append(value)
    lo, hi = np.quantile(np.array(draws), [0.025, 0.975], method="linear")
    return {
        "rho": rho,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": len(clean),
        "n_targets": len(targets),
        "n_boot": B_BOOT,
        "seed": seed,
    }


def _same_state_source_rows(
    rows: list[dict[str, str]],
    states: dict[str, str],
    *,
    computable_field: str | None = None,
) -> list[dict[str, str]]:
    out = []
    for row in rows:
        src, tgt = row.get("source_plant_id"), row.get("target_plant_id")
        if not src or not tgt or states.get(src) != states.get(tgt):
            continue
        if computable_field and not _flag(row.get(computable_field)):
            continue
        out.append(row)
    return out


def _same_state_pair_rows(
    rows: list[dict[str, str]],
    states: dict[str, str],
    *,
    computable_field: str | None = None,
) -> list[dict[str, str]]:
    out = []
    for row in rows:
        a, b = row.get("plant_a"), row.get("plant_b")
        if not a or not b or states.get(a) != states.get(b):
            continue
        if computable_field and not _flag(row.get(computable_field)):
            continue
        out.append(row)
    return out


def same_state_robustness(root: Path, states: dict[str, str], primary_plants: set[str]) -> dict[str, Any]:
    r7_dir = _same_state_source_rows(
        _read_csv(root / "artifacts/s12/p2/S12_P2_R7_DIRECTIONAL.csv"), states
    )
    r7_pairs = _same_state_pair_rows(
        _read_csv(root / "artifacts/s12/p2/S12_P2_R7_PAIRS.csv"), states
    )

    adaptive_dir = _same_state_source_rows(
        _read_csv(root / "artifacts/s12/p3/S12_P3_R9_DIRECTIONAL.csv"),
        states,
        computable_field="computable",
    )
    adaptive_pairs = _same_state_pair_rows(
        _read_csv(root / "artifacts/s12/p3/S12_P3_R9_ASYMMETRY.csv"),
        states,
        computable_field="asymmetry_computable",
    )

    duration_dir = _same_state_source_rows(
        _read_csv(root / "artifacts/s12/p6/S12_P6_R10_DIRECTIONAL.csv"),
        states,
        computable_field="computable",
    )
    duration_pairs = _same_state_pair_rows(
        _read_csv(root / "artifacts/s12/p6/S12_P6_R10_ASYMMETRY.csv"),
        states,
        computable_field="asymmetry_computable",
    )

    calibration_dir = _same_state_source_rows(
        _read_csv(root / "artifacts/s12/p4/S12_P4_DIRECTIONAL.csv"),
        states,
        computable_field="computable",
    )
    calibration_pairs = _same_state_pair_rows(
        _read_csv(root / "artifacts/s12/p4/S12_P4_RQ2_PAIRS.csv"), states
    )

    pooled = _same_state_source_rows(
        _read_csv(root / "artifacts/s12/p8/S12_P8_DIRECTIONAL.csv"),
        states,
        computable_field="computable",
    )

    half = _same_state_source_rows(
        _read_csv(root / "artifacts/s12/p1/S12_P1_OTG_HALF_DIRECTIONAL.csv"),
        states,
        computable_field="computable",
    )
    placebo = [
        row
        for row in _read_csv(root / "artifacts/s12/p1/S12_P1_PLACEBO_PLANT_SUMMARY.csv")
        if row.get("plant_id") in primary_plants
    ]
    chrono = [
        float(row["otg_placebo_chrono"])
        for row in placebo
        if _flag(row.get("computable_chrono")) and row.get("otg_placebo_chrono") not in (None, "")
    ]
    interleaved = [
        float(row["otg_placebo_interleaved"])
        for row in placebo
        if _flag(row.get("computable_interleaved")) and row.get("otg_placebo_interleaved") not in (None, "")
    ]
    p95_chrono = float(np.quantile(chrono, 0.95, method="linear")) if chrono else None
    p95_interleaved = float(np.quantile(interleaved, 0.95, method="linear")) if interleaved else None
    half_values = [float(row["otg_abs"]) for row in half]
    primary_rows = [
        row
        for row in _primary_directional(
            _read_csv(root / "artifacts/s07/S07_OTG_DIRECTIONAL.csv")
        )
        if _same_state_direction(row, states)
    ]
    distance_rows = [
        row
        for row in _read_csv(root / "artifacts/s12/p9/S12_P9_DIRECTIONAL_DISTANCE.csv")
        if row.get("group_id") in PRIMARY and _same_state_direction(row, states)
    ]

    def cal(level: str) -> dict[str, Any]:
        field = {"k0": "otg_0", "k1": "otg_1", "k2": "otg_2"}[level]
        pairs = [row for row in calibration_pairs if row.get("level") == level]
        return {
            "rq1": _plant_balanced_field(calibration_dir, field),
            "rq2": _plant_balanced_pair_field(pairs, "asymmetry_abs"),
            "n_directional": len(calibration_dir),
            "n_pairs": len(pairs),
        }

    return {
        "retention_ge_0_5": {
            "rq1": _plant_balanced_field(r7_dir, "otg_abs"),
            "rq2": _plant_balanced_pair_field(r7_pairs, "asymmetry_abs"),
            "n_directional": len(r7_dir),
            "n_pairs": len(r7_pairs),
        },
        "adaptive_scaler": {
            "rq1": _plant_balanced_field(adaptive_dir, "otg_abs"),
            "rq2": _plant_balanced_pair_field(adaptive_pairs, "asymmetry_abs"),
            "n_directional": len(adaptive_dir),
            "n_pairs": len(adaptive_pairs),
        },
        "matched_duration": {
            "rq1": _plant_balanced_field(duration_dir, "otg_abs"),
            "rq2": _plant_balanced_pair_field(duration_pairs, "asymmetry_abs"),
            "n_directional": len(duration_dir),
            "n_pairs": len(duration_pairs),
        },
        "calibration": {"k0": cal("k0"), "k1": cal("k1"), "k2": cal("k2")},
        "pooled": {
            "row_weighted_otg": _plant_balanced_field(pooled, "otg_pool_row"),
            "plant_balanced_otg": _plant_balanced_field(pooled, "otg_pool_bal"),
            "gain_row_vs_twin": _plant_balanced_field(pooled, "gain_row_vs_twin"),
            "gain_bal_vs_twin": _plant_balanced_field(pooled, "gain_bal_vs_twin"),
            "n_directional": len(pooled),
        },
        "temporal_placebo": {
            "n_plants": len(placebo),
            "n_chrono": len(chrono),
            "n_interleaved": len(interleaved),
            "p95_chrono": p95_chrono,
            "p95_interleaved": p95_interleaved,
            "half_history_rq1": _plant_balanced_field(half, "otg_abs"),
            "n_half_directional": len(half),
            "n_half_above_p95_chrono": (
                sum(value > p95_chrono for value in half_values) if p95_chrono is not None else None
            ),
            "n_half_above_p95_interleaved": (
                sum(value > p95_interleaved for value in half_values)
                if p95_interleaved is not None
                else None
            ),
        },
        "support_association": {
            "absolute": _spearman_cluster(
                primary_rows, "support_retention", "otg_abs", seed=4201
            ),
            "relative": _spearman_cluster(
                primary_rows, "support_retention", "otg_rel", seed=4202
            ),
        },
        "environment": {
            "ed_full_retention": _spearman_cluster(
                distance_rows, "ed_full", "support_retention", seed=4203
            ),
            "mmd_full_retention": _spearman_cluster(
                distance_rows, "mmd2_full", "support_retention", seed=4204
            ),
            "ed_supported_otg": _spearman_cluster(
                distance_rows, "ed_supported", "otg_abs", seed=4205
            ),
            "mmd_supported_otg": _spearman_cluster(
                distance_rows, "mmd2_supported", "otg_abs", seed=4206
            ),
        },
    }


def run_science(root: Path, sot: dict[str, Any]) -> dict[str, Any]:
    if not OPERATIONAL_TWIN_REQUIRES_SAME_STATE:
        raise RuntimeError("OPERATIONAL_TWIN_REQUIRES_SAME_STATE is off")
    members = _read_csv(root / "artifacts/twins/members.csv")
    directional = _read_csv(root / "artifacts/s07/S07_OTG_DIRECTIONAL.csv")
    asymmetry = _read_csv(root / "artifacts/s07/S07_ASYMMETRY.csv")
    sources = _read_csv(root / "artifacts/rq3/source_contrasts.csv")
    states = state_of_members(members)

    primary = _primary_directional(directional)
    primary_pairs = [row for row in asymmetry if row.get("group_id") in PRIMARY]
    same = [row for row in primary if _same_state_direction(row, states)]
    cross = [row for row in primary if not _same_state_direction(row, states)]
    same_pairs = [row for row in primary_pairs if _same_state_pair(row, states)]
    cross_pairs = [row for row in primary_pairs if not _same_state_pair(row, states)]

    baseline_rq1 = plant_balanced_from(primary)
    baseline_rq2 = asymmetry_balanced_from(primary_pairs)
    baseline_targets = _rq3_targets(sources, states, same_state_only=False)
    baseline_rq3 = _fleet(baseline_targets)
    stored_rq1 = float(sot["results"]["tables"]["rq1"])
    stored_rq2 = float(sot["results"]["tables"]["rq2"])
    stored_rq3 = float(sot["results"]["tables"]["rq3"])
    if baseline_rq1 is None or abs(baseline_rq1 - stored_rq1) > TOL:
        raise RuntimeError(f"baseline RQ1 {baseline_rq1} != stored {stored_rq1}")
    if baseline_rq2 is None or abs(baseline_rq2 - stored_rq2) > TOL:
        raise RuntimeError(f"baseline RQ2 {baseline_rq2} != stored {stored_rq2}")
    if baseline_rq3 is None or abs(baseline_rq3 - stored_rq3) > TOL:
        raise RuntimeError(f"baseline RQ3 {baseline_rq3} != stored {stored_rq3}")

    revised_rq1 = plant_balanced_from(same)
    revised_rq2 = asymmetry_balanced_from(same_pairs)
    revised_targets = _rq3_targets(sources, states, same_state_only=True)
    revised_rq3 = _fleet(revised_targets)
    per_target = _per_target_otg(same)
    primary_plants = {row["target_plant_id"] for row in same} | {row["source_plant_id"] for row in same}
    rq1_ci = _cluster_ci(per_target)
    rq3_ci = _cluster_ci({r["target_plant_id"]: float(r["delta_j"]) for r in revised_targets})
    rel = _dist([_f(row["otg_rel"]) for row in same if _flag(row.get("otg_rel_defined"))])
    abs_dist = _dist([_f(row["otg_abs"]) for row in same])
    retention = _dist([_f(row["support_retention"]) for row in same])
    planned_same = [
        row
        for row in directional
        if row.get("group_id") in PRIMARY
        and row.get("model_family") == FAM_SPLINE
        and row.get("support_rule") == CS4["id"]
        and _same_state_direction(row, states)
    ]
    computable_pairs = [row for row in same_pairs if _flag(row.get("asymmetry_computable"))]
    asymmetry_abs = _dist([_f(row["asymmetry_abs"]) for row in computable_pairs])
    max_pair = max(computable_pairs, key=lambda row: _f(row["asymmetry_abs"])) if computable_pairs else None
    prior_rel = _dist([_f(row["otg_rel"]) for row in primary if _flag(row.get("otg_rel_defined"))])
    loo = _leave_one_plant(same, revised_rq1 if revised_rq1 is not None else 0.0)
    max_abs = max(same, key=lambda row: _f(row["otg_abs"]))
    max_rel = max(
        (row for row in same if _flag(row.get("otg_rel_defined"))),
        key=lambda row: _f(row["otg_rel"]),
    )
    dropped_plants = sorted({row["source_plant_id"] for row in cross} | {row["target_plant_id"] for row in cross})
    singleton = sorted(pid for pid, gid in ((r["plant_id"], r["group_id"]) for r in members if r["group_id"] in PRIMARY) if pid not in {row["target_plant_id"] for row in same} and pid not in {row["source_plant_id"] for row in same})

    prior_c8 = sot["results"]["primary_uncertainty"]["rq3_fixed_set"]
    baseline_rq1_ci = _cluster_ci(_per_target_otg(primary))
    baseline_rq3_ci = _cluster_ci({r["target_plant_id"]: float(r["delta_j"]) for r in baseline_targets})
    return {
        "revision": OPERATIONAL_TWIN_REVISION,
        "rule": "exact technical twin key AND same brazil_federative_unit",
        "models_refit": False,
        "inputs": {
            "directional": "artifacts/s07/S07_OTG_DIRECTIONAL.csv",
            "asymmetry": "artifacts/s07/S07_ASYMMETRY.csv",
            "rq3_sources": "artifacts/rq3/source_contrasts.csv",
        },
        "baseline": {
            "rq1_plant_balanced": baseline_rq1,
            "rq2_plant_balanced_abs_asymmetry": baseline_rq2,
            "rq3_D_fleet": baseline_rq3,
            "n_computable_directional": len(primary),
            "n_computable_pairs": sum(1 for row in primary_pairs if _flag(row.get("asymmetry_computable"))),
            "otg_rel_p75": prior_rel["p75"],
            "rq3_ci_method": prior_c8.get("method"),
            "rq3_ci_low": prior_c8.get("ci_low"),
            "rq3_ci_high": prior_c8.get("ci_high"),
            "rq3_ci_excludes_zero": bool(float(prior_c8["ci_low"]) > 0.0 or float(prior_c8["ci_high"]) < 0.0),
            "rq1_cluster_ci": baseline_rq1_ci,
            "rq3_cluster_ci": baseline_rq3_ci,
        },
        "revised": {
            "rq1_plant_balanced": revised_rq1,
            "rq2_plant_balanced_abs_asymmetry": revised_rq2,
            "rq3_D_fleet": revised_rq3,
            "n_computable_directional": len(same),
            "n_planned_directional": len(planned_same),
            "n_noncomputable_directional": len(planned_same) - len(same),
            "n_targets_rq1": len(per_target),
            "n_unordered_pairs": len(same_pairs),
            "n_computable_pairs": len(computable_pairs),
            "support_retention": retention,
            "asymmetry_abs": asymmetry_abs,
            "max_asymmetry_pair": None
            if max_pair is None
            else {
                "plant_a": max_pair["plant_a"],
                "plant_b": max_pair["plant_b"],
                "asymmetry_abs": _f(max_pair["asymmetry_abs"]),
                "state": states.get(max_pair["plant_a"]),
            },
            "n_rq3_targets": len(revised_targets),
            "n_rq3_positive_targets": sum(1 for r in revised_targets if float(r["delta_j"]) > 0.0),
            "n_rq3_negative_targets": sum(1 for r in revised_targets if float(r["delta_j"]) < 0.0),
            "otg_abs": abs_dist,
            "otg_rel": rel,
            "max_absolute_direction": {
                "source_plant_id": max_abs["source_plant_id"],
                "target_plant_id": max_abs["target_plant_id"],
                "state": states.get(max_abs["target_plant_id"]),
                "otg_abs": _f(max_abs["otg_abs"]),
                "otg_rel": _f(max_abs["otg_rel"]),
                "support_retention": _f(max_abs["support_retention"]),
            },
            "max_relative_direction": {
                "source_plant_id": max_rel["source_plant_id"],
                "target_plant_id": max_rel["target_plant_id"],
                "state": states.get(max_rel["target_plant_id"]),
                "otg_abs": _f(max_rel["otg_abs"]),
                "otg_rel": _f(max_rel["otg_rel"]),
                "support_retention": _f(max_rel["support_retention"]),
            },
            "source_spread": _source_spread(same),
            "by_state": _by_state(same, states),
            "rq3_targets": revised_targets,
            "robustness": same_state_robustness(root, states, primary_plants),
            "rq1_cluster_ci": rq1_ci,
            "rq3_cluster_ci": rq3_ci,
            "leave_one_plant_rq1": {k: v for k, v in loo.items() if k != "replicates"},
            "plants_without_same_state_partner": singleton,
        },
        "cross_state_secondary": {
            "n_computable_directional": len(cross),
            "rq1_plant_balanced": plant_balanced_from(cross),
            "rq2_plant_balanced_abs_asymmetry": asymmetry_balanced_from(cross_pairs),
            "plants_appearing": dropped_plants,
        },
        "same_directions": same,
        "same_pairs": same_pairs,
        "rq3_targets": revised_targets,
    }
