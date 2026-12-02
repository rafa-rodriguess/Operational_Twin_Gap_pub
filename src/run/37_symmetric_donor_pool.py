"""37 — symmetric non-twin donor pool and donor-specific quality (frozen spec)."""

from __future__ import annotations

from datetime import datetime, timezone

from src.contracts import StageContext, StageResult, ValidationRecord
from src.io import artifact, dump_json, write_csv
from src.lib.symmetric_donor_pool import run_science
from src.run._ledger import ledger_patch

STAGE = "symmetric_donor_pool"


def run(ctx: StageContext) -> StageResult:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        science = run_science(ctx.root, ctx.sot)
    except Exception as exc:
        return StageResult(
            status="STOP",
            message=f"stage 37 failed: {exc}",
            sot_patch={"results": {STAGE: {"status": "STOP", "finished_at_utc": now, "error": str(exc)}}},
            artifacts=[],
            validations=[ValidationRecord("run_science", False, str(exc))],
        )
    out = ctx.root / "artifacts/s37_symmetric_donor_pool"
    write_csv(out / "S37_CELLS.csv", science.pop("cells"))
    write_csv(out / "S37_DONOR_STATS.csv", science.pop("donor_stats"))
    norm = science.pop("normalization")
    write_csv(out / "S37_NORMALIZATION_CHECK.csv", norm, sorted({k for r in norm for k in r}))
    dump_json(out / "S37_SUMMARY.json", science)
    recs = [artifact(ctx.root, p) for p in sorted(out.glob("*")) if p.is_file()]
    vals = [ValidationRecord(k, bool(v["passed"]), str(v)) for k, v in science["validations"].items()]
    ok = all(v.passed for v in vals)
    payload = {"status": "GO" if ok else "STOP", "finished_at_utc": now, "models_refit": "12 non-primary donors (R8 procedure)", **science}
    return StageResult(
        status="GO" if ok else "STOP",
        message=f"stage 37 verdicts {science['verdicts']}",
        sot_patch=ledger_patch(stage=STAGE, now=now, payload=payload, recs=recs),
        artifacts=recs,
        validations=vals,
    )
