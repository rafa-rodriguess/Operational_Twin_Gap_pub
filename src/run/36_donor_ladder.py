"""36 — donor ladder: same datasheet or same place? (frozen spec, post-result analysis)."""

from __future__ import annotations

from datetime import datetime, timezone

from src.contracts import StageContext, StageResult, ValidationRecord
from src.io import artifact, dump_json, write_csv
from src.lib.donor_ladder import run_science
from src.run._ledger import ledger_patch

STAGE = "donor_ladder"


def run(ctx: StageContext) -> StageResult:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        science = run_science(ctx.root, ctx.sot)
    except Exception as exc:
        return StageResult(
            status="STOP",
            message=f"stage 36 failed: {exc}",
            sot_patch={"results": {STAGE: {"status": "STOP", "finished_at_utc": now, "error": str(exc)}}},
            artifacts=[],
            validations=[ValidationRecord("run_science", False, str(exc))],
        )
    out = ctx.root / "artifacts/s36_donor_ladder"
    rows = science.pop("rows")
    write_csv(out / "S36_DONOR_ROWS.csv", rows)
    dump_json(out / "S36_SUMMARY.json", science)
    recs = [artifact(ctx.root, p) for p in sorted(out.glob("*")) if p.is_file()]
    vals = [ValidationRecord(k, bool(v["passed"]), str(v)) for k, v in science["validations"].items()]
    ok = all(v.passed for v in vals)
    payload = {"status": "GO" if ok else "STOP", "finished_at_utc": now, "models_refit": "NS controls only (R8 procedure)", **science}
    return StageResult(
        status="GO" if ok else "STOP",
        message=f"stage 36 verdicts {science['verdicts']}",
        sot_patch=ledger_patch(stage=STAGE, now=now, payload=payload, recs=recs),
        artifacts=recs,
        validations=vals,
    )
