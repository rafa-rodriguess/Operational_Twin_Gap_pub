"""31 — operational twins: same datasheet and same federative unit."""

from __future__ import annotations

from datetime import datetime, timezone

from src.contracts import StageContext, StageResult, ValidationRecord
from src.io import artifact, dump_json, write_csv
from src.lib.same_state_twins import render_paper_figures, run_science
from src.run._ledger import ledger_patch


def run(ctx: StageContext) -> StageResult:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        science = run_science(ctx.root, ctx.sot)
    except Exception as exc:
        return StageResult(
            status="STOP",
            message=f"same-state revision failed: {exc}",
            sot_patch={"results": {"same_state_twins": {"status": "STOP", "finished_at_utc": now, "error": str(exc)}}},
            artifacts=[],
            validations=[ValidationRecord("baseline_reconstruction", False, str(exc))],
        )

    out = ctx.root / "artifacts/s31_same_state_twins"
    directions = science.pop("same_directions")
    pairs = science.pop("same_pairs")
    targets = science.pop("rq3_targets")
    figures = render_paper_figures(ctx.root, directions, targets, science["revised"], ctx.root / "paper")
    science["figures"] = [str(path.relative_to(ctx.root)) for path in figures]
    write_csv(out / "S31_DIRECTIONAL_SAME_STATE.csv", directions, list(directions[0].keys()) if directions else ["group_id"])
    write_csv(out / "S31_ASYMMETRY_SAME_STATE.csv", pairs, list(pairs[0].keys()) if pairs else ["group_id"])
    write_csv(out / "S31_RQ3_TARGETS.csv", targets, list(targets[0].keys()) if targets else ["target_plant_id"])
    dump_json(out / "S31_SUMMARY.json", science)
    recs = [artifact(ctx.root, path) for path in sorted(out.glob("*")) if path.is_file()]
    recs.extend(artifact(ctx.root, figure) for figure in figures)
    revised = science["revised"]
    payload = {
        "status": "GO",
        "finished_at_utc": now,
        **science,
    }
    return StageResult(
        status="GO",
        message=(
            f"GO — same-state twins RQ1={revised['rq1_plant_balanced']} "
            f"RQ2={revised['rq2_plant_balanced_abs_asymmetry']} RQ3={revised['rq3_D_fleet']}"
        ),
        sot_patch=ledger_patch(stage="same_state_twins", now=now, payload=payload, recs=recs),
        artifacts=recs,
        validations=[
            ValidationRecord("baseline_reconstruction", True, "rq1 rq2 rq3 match results.tables"),
            ValidationRecord("same_state_rq1", revised["rq1_plant_balanced"] is not None, str(revised["n_computable_directional"])),
            ValidationRecord("same_state_rq3", revised["rq3_D_fleet"] is not None, str(revised["n_rq3_targets"])),
        ],
    )
