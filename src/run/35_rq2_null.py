"""35 — within-plant noise reference for RQ2 asymmetry (frozen spec, no refits)."""

from __future__ import annotations

from datetime import datetime, timezone

from src.contracts import StageContext, StageResult, ValidationRecord
from src.io import artifact, dump_json, write_csv
from src.lib.rq2_null import run_science
from src.run._ledger import ledger_patch

STAGE = "rq2_null"


def run(ctx: StageContext) -> StageResult:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        science = run_science(ctx.root, ctx.sot)
    except Exception as exc:
        return StageResult(
            status="STOP",
            message=f"stage 35 failed: {exc}",
            sot_patch={"results": {STAGE: {"status": "STOP", "finished_at_utc": now, "error": str(exc)}}},
            artifacts=[],
            validations=[ValidationRecord("run_science", False, str(exc))],
        )
    out = ctx.root / "artifacts/s35_rq2_null"
    placebo = science.pop("placebo_rows")
    pairs = science.pop("pairs")
    write_csv(out / "S35_PLACEBO_ASYMMETRY.csv", placebo, sorted({k for r in placebo for k in r}))
    write_csv(out / "S35_PAIRS.csv", pairs)
    dump_json(out / "S35_SUMMARY.json", science)
    recs = [artifact(ctx.root, p) for p in sorted(out.glob("*")) if p.is_file()]
    vals = [ValidationRecord(k, bool(v["passed"]), str(v)) for k, v in science["validations"].items()]
    ok = all(v.passed for v in vals)
    payload = {"status": "GO" if ok else "STOP", "finished_at_utc": now, "models_refit": False, **science}
    return StageResult(
        status="GO" if ok else "STOP",
        message=f"stage 35 {science['interpretation']}",
        sot_patch=ledger_patch(stage=STAGE, now=now, payload=payload, recs=recs),
        artifacts=recs,
        validations=vals,
    )
