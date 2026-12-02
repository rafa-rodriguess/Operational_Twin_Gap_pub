"""Stage 40 — descriptive check: does each donor's TRAIN period end before the target's TEST period?"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from src.lib.strengthening_common import within_uf_directions


def run_science(root: Path) -> dict[str, Any]:
    t = pq.read_table(root / "artifacts/s04/S04_ANALYTIC_INDEX.parquet").to_pydict()
    rng: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for p, d, s in zip(t["plant_id"], t["datetime_raw"], t["split"]):
        r = rng[p].setdefault(s, [d, d])
        r[0], r[1] = min(r[0], d), max(r[1], d)
    rows = []
    for r in within_uf_directions(root):
        i, j = r["source_plant_id"], r["target_plant_id"]
        tr_end, te_start = rng[i]["train"][1], rng[j]["test"][0]
        overlap_days = (date.fromisoformat(tr_end[:10]) - date.fromisoformat(te_start[:10])).days
        rows.append({"source_plant_id": i, "target_plant_id": j, "donor_train_end": tr_end, "target_test_start": te_start,
                     "donor_train_ends_before_target_test": tr_end < te_start, "overlap_days": max(0, overlap_days)})
    n_before = sum(r["donor_train_ends_before_target_test"] for r in rows)
    return {
        "n_directions": len(rows),
        "n_donor_train_before_target_test": n_before,
        "n_overlapping": len(rows) - n_before,
        "max_overlap_days": max(r["overlap_days"] for r in rows),
        "overlapping": [f"{r['source_plant_id']}->{r['target_plant_id']}" for r in rows if not r["donor_train_ends_before_target_test"]],
        "rows": rows,
    }
