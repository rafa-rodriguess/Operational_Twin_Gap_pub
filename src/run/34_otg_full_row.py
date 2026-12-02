"""34 — OTG on all target TEST rows, without the support restriction (frozen spec, no refits)."""

from __future__ import annotations

from datetime import datetime, timezone

from src.contracts import StageContext, StageResult, ValidationRecord
from src.io import artifact, dump_json, write_csv
from src.lib.otg_full_row import run_science
from src.run._ledger import ledger_patch

STAGE = "otg_full_row"


def run(ctx: StageContext) -> StageResult:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        science = run_science(ctx.root)
    except Exception as exc:
        return StageResult(
            status="STOP",
            message=f"stage 34 failed: {exc}",
            sot_patch={"results": {STAGE: {"status": "STOP", "finished_at_utc": now, "error": str(exc)}}},
            artifacts=[],
            validations=[ValidationRecord("run_science", False, str(exc))],
        )
    out = ctx.root / "artifacts/s34_otg_full_row"
    rows = science.pop("directional_rows")
    pairs = science.pop("pairs")
    fields = sorted({k for r in rows for k in r})
    write_csv(out / "S34_DIRECTIONAL.csv", rows, fields)
    write_csv(out / "S34_PAIRS.csv", pairs)
    dump_json(out / "S34_SUMMARY.json", science)
    recs = [artifact(ctx.root, p) for p in sorted(out.glob("*")) if p.is_file()]
    vals = [ValidationRecord(k, bool(v["passed"]), str(v)) for k, v in science["validations"].items()]
    ok = all(v.passed for v in vals)
    payload = {"status": "GO" if ok else "STOP", "finished_at_utc": now, "models_refit": False, **science}
    return StageResult(
        status="GO" if ok else "STOP",
        message=f"stage 34 RQ1_full={science['primary']['F1_rq1_full']['point']}",
        sot_patch=ledger_patch(stage=STAGE, now=now, payload=payload, recs=recs),
        artifacts=recs,
        validations=vals,
    )
