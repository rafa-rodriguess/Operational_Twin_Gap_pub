"""40 — donor TRAIN vs target TEST chronology (descriptive, no models)."""

from __future__ import annotations

from datetime import datetime, timezone

from src.contracts import StageContext, StageResult, ValidationRecord
from src.io import artifact, dump_json, write_csv
from src.lib.chronology_check import run_science
from src.run._ledger import ledger_patch

STAGE = "chronology_check"


def run(ctx: StageContext) -> StageResult:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    science = run_science(ctx.root)
    out = ctx.root / "artifacts/s40_chronology_check"
    write_csv(out / "S40_DIRECTIONS.csv", science.pop("rows"))
    dump_json(out / "S40_SUMMARY.json", science)
    recs = [artifact(ctx.root, p) for p in sorted(out.glob("*")) if p.is_file()]
    ok = science["n_directions"] == 35
    return StageResult(
        status="GO" if ok else "STOP",
        message=f"stage 40 {science['n_donor_train_before_target_test']}/{science['n_directions']} donor TRAIN before target TEST",
        sot_patch=ledger_patch(stage=STAGE, now=now, payload={"status": "GO" if ok else "STOP", "finished_at_utc": now, **science}, recs=recs),
        artifacts=recs,
        validations=[ValidationRecord("n_directions", ok, str(science["n_directions"]))],
    )
