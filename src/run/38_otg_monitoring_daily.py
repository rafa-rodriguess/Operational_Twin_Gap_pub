"""38 — daily-aggregated monitoring consequence (frozen spec, no refits)."""

from __future__ import annotations

from datetime import datetime, timezone

from src.contracts import StageContext, StageResult, ValidationRecord
from src.io import artifact, dump_json, write_csv
from src.lib.otg_monitoring_daily import run_science
from src.run._ledger import ledger_patch

STAGE = "otg_monitoring_daily"


def run(ctx: StageContext) -> StageResult:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        science = run_science(ctx.root)
    except Exception as exc:
        return StageResult(
            status="STOP",
            message=f"stage 38 failed: {exc}",
            sot_patch={"results": {STAGE: {"status": "STOP", "finished_at_utc": now, "error": str(exc)}}},
            artifacts=[],
            validations=[ValidationRecord("run_science", False, str(exc))],
        )
    out = ctx.root / "artifacts/s38_otg_monitoring_daily"
    rows = science.pop("directional_rows")
    write_csv(out / "S38_DIRECTIONAL.csv", rows)
    dump_json(out / "S38_SUMMARY.json", science)
    recs = [artifact(ctx.root, p) for p in sorted(out.glob("*")) if p.is_file()]
    vals = [ValidationRecord(k, bool(v["passed"]), str(v)) for k, v in science["validations"].items()]
    ok = all(v.passed for v in vals)
    payload = {"status": "GO" if ok else "STOP", "finished_at_utc": now, "models_refit": False, **science}
    p = science["primary"]
    return StageResult(
        status="GO" if ok else "STOP",
        message=f"stage 38 {science['interpretation']}",
        sot_patch=ledger_patch(stage=STAGE, now=now, payload=payload, recs=recs),
        artifacts=recs,
        validations=vals,
    )
