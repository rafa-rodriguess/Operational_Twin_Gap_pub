"""Shared helpers for stages 33-35 (INDIN strengthening). No model is refit here."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pyarrow.parquet as pq

from config.protocol import CS4, FAM_SPLINE, FEATURES_SIX_CORE, TARGET_PRIMARY
from src.io import read_csv
from src.lib.same_state_twins import _cluster_ci

PANEL = "artifacts/p02c/P02C_PLANT_PANEL.parquet"
TOL = 1e-9


def flag(v: Any) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes"}


def within_uf_directions(root: Path) -> list[dict[str, str]]:
    rows = read_csv(root / "artifacts/s31_same_state_twins/S31_DIRECTIONAL_SAME_STATE.csv")
    return [r for r in rows if flag(r["computable"])]


def s06_metrics(root: Path, family: str = FAM_SPLINE) -> dict[tuple[str, str], dict[str, str]]:
    rows = read_csv(root / "artifacts/s06/S06_TRANSFER_METRICS.csv")
    return {
        (r["source_plant_id"], r["target_plant_id"]): r
        for r in rows
        if r["model_family"] == family and r["support_rule"] == CS4["id"]
    }


def s06_predictions(root: Path, family: str = FAM_SPLINE) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    t = pq.read_table(root / "artifacts/s06/S06_CROSS_PLANT_PREDICTIONS.parquet").to_pydict()
    acc: dict[tuple[str, str], dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for i in range(len(t["datetime_raw"])):
        if t["model_family"][i] != family:
            continue
        a = acc[(t["source_plant_id"][i], t["target_plant_id"][i])]
        a["datetime_raw"].append(t["datetime_raw"][i])
        a["y_true"].append(t["y_true"][i])
        a["y_transfer"].append(t["y_pred_transfer"][i])
        a["y_local"].append(t["y_pred_local"][i])
    return {
        k: {
            "datetime_raw": np.array(v["datetime_raw"], dtype=object),
            "y_true": np.asarray(v["y_true"], float),
            "y_transfer": np.asarray(v["y_transfer"], float),
            "y_local": np.asarray(v["y_local"], float),
        }
        for k, v in acc.items()
    }


def split_index(root: Path) -> dict[tuple[str, str], str]:
    t = pq.read_table(root / "artifacts/s04/S04_ANALYTIC_INDEX.parquet").to_pydict()
    return {(p, d): s for p, d, s in zip(t["plant_id"], t["datetime_raw"], t["split"])}


def local_predictions(root: Path, file: str, family: str = FAM_SPLINE) -> dict[str, dict[str, np.ndarray]]:
    t = pq.read_table(root / file).to_pydict()
    acc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    sel = t.get("selected_model_only")
    for i in range(len(t["datetime_raw"])):
        if t["model_family"][i] != family or (sel is not None and not sel[i]):
            continue
        a = acc[t["plant_id"][i]]
        a["datetime_raw"].append(t["datetime_raw"][i])
        a["y_true"].append(t["y_true"][i])
        a["y_pred"].append(t["y_pred"][i])
    return {
        p: {
            "datetime_raw": np.array(v["datetime_raw"], dtype=object),
            "y_true": np.asarray(v["y_true"], float),
            "y_pred": np.asarray(v["y_pred"], float),
        }
        for p, v in acc.items()
    }


def panel_features(root: Path, plant_id: str, datetimes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Six core features and primary target for the given rows, in the given order."""
    cols = ", ".join(FEATURES_SIX_CORE)
    con = duckdb.connect()
    tbl = con.execute(
        f"SELECT CAST(datetime_raw AS VARCHAR) AS dt, {cols}, {TARGET_PRIMARY} AS y "
        f"FROM read_parquet(?) WHERE plant_id = ?",
        [str(root / PANEL), plant_id],
    ).fetchall()
    con.close()
    by_dt = {r[0]: r[1:] for r in tbl}
    X = np.empty((len(datetimes), len(FEATURES_SIX_CORE)), float)
    y = np.empty(len(datetimes), float)
    for k, dt in enumerate(datetimes):
        rec = by_dt[dt]
        X[k] = [float(v) for v in rec[:-1]]
        y[k] = float(rec[-1])
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError(f"non-finite features for {plant_id}")
    return X, y


_MODELS: dict[tuple[str, str], Any] = {}


def full_model(root: Path, plant_id: str, family: str = FAM_SPLINE):
    key = (plant_id, family)
    if key not in _MODELS:
        _MODELS[key] = joblib.load(root / f"artifacts/s04/models/{plant_id}/{family}/full.joblib")
    return _MODELS[key]


def plant_balanced(rows: list[dict[str, Any]], field: str) -> tuple[float | None, dict[str, float]]:
    by_t: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = r.get(field)
        if v is not None:
            by_t[r["target_plant_id"]].append(float(v))
    per_t = {t: float(np.mean(v)) for t, v in by_t.items()}
    if not per_t:
        return None, {}
    return float(np.mean(list(per_t.values()))), per_t


def estimate(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    point, per_t = plant_balanced(rows, field)
    ci = _cluster_ci(per_t) if per_t else None
    return {"point": point, "n_targets": len(per_t), "n_directions": sum(r.get(field) is not None for r in rows), "ci": ci}


def pair_asymmetry(rows: list[dict[str, Any]], field: str) -> tuple[float | None, list[dict[str, Any]]]:
    d = {(r["source_plant_id"], r["target_plant_id"]): r[field] for r in rows if r.get(field) is not None}
    pairs = []
    by_p: dict[str, list[float]] = defaultdict(list)
    for (a, b), v in sorted(d.items()):
        if a < b and (b, a) in d:
            asym = abs(float(v) - float(d[(b, a)]))
            pairs.append({"plant_a": a, "plant_b": b, "asymmetry_abs": asym})
            by_p[a].append(asym)
            by_p[b].append(asym)
    if not by_p:
        return None, pairs
    return float(np.mean([np.mean(v) for v in by_p.values()])), pairs


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(yhat - y)))
