"""32 — within-UF HGB arm, RQ3 control dependence, and reporting facts (no refits)."""

from __future__ import annotations

from datetime import datetime, timezone

from src.contracts import StageContext, StageResult, ValidationRecord
from src.io import artifact, dump_json, write_csv
from src.lib.same_state_strengthening import run_science
from src.run._ledger import ledger_patch


def run(ctx: StageContext) -> StageResult:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        science = run_science(ctx.root, ctx.sot)
    except Exception as exc:
        return StageResult(
            status="STOP",
            message=f"same-state strengthening failed: {exc}",
            sot_patch={"results": {"same_state_strengthening": {"status": "STOP", "finished_at_utc": now, "error": str(exc)}}},
            artifacts=[],
            validations=[ValidationRecord("run_science", False, str(exc))],
        )

    out = ctx.root / "artifacts/s32_same_state_strengthening"
    rq3 = science["rq3_control_dependence_same_state"]
    cells = rq3.pop("cells")
    loco = rq3.pop("loco_rows")
    write_csv(out / "S32_RQ3_SAME_STATE_CELLS.csv", cells)
    write_csv(out / "S32_RQ3_SAME_STATE_LOCO.csv", loco)
    dump_json(out / "S32_SUMMARY.json", science)
    recs = [artifact(ctx.root, p) for p in sorted(out.glob("*")) if p.is_file()]

    hgb = science["hgb_same_state"]
    v = [
        ValidationRecord(
            "spline_reconstruction",
            hgb["reconstruction_spline"]["matches_revised"],
            f"rq1={hgb['reconstruction_spline']['rq1']} rq2={hgb['reconstruction_spline']['rq2']}",
        ),
        ValidationRecord("hgb_same_directions", hgb["n_directional"] == hgb["reconstruction_spline"]["n_directional"], str(hgb["n_directional"])),
        ValidationRecord("rq3_primary_reconstruction", rq3["primary_reconstruction"]["matches_revised"], str(rq3["primary_reconstruction"]["fleet"])),
    ]
    ok = all(x.passed for x in v)
    payload = {"status": "GO" if ok else "STOP", "finished_at_utc": now, "models_refit": False, **science}
    return StageResult(
        status="GO" if ok else "STOP",
        message=f"GO — within-UF HGB RQ1={hgb['rq1']} RQ2={hgb['rq2']}; RQ3 state-shared n={rq3['state_shared']['n_assignments']}",
        sot_patch=ledger_patch(stage="same_state_strengthening", now=now, payload=payload, recs=recs),
        artifacts=recs,
        validations=v,
    )
