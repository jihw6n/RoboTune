"""Append-only measurement log (JSON lines) and its tabular view."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .space import ConfigSpace

SCHEMA = 1


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class MeasurementStore:
    """One JSONL file per target: `<dir>/measurements.jsonl` plus `<dir>/meta.json`."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.path = self.dir / "measurements.jsonl"
        self.meta_path = self.dir / "meta.json"

    # ---- writing
    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        self.dir.mkdir(parents=True, exist_ok=True)
        record = {"schema": SCHEMA, "id": record.get("id") or new_id(), "ts": record.get("ts") or now_iso(), **record}
        with self.path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False, default=_jsonable) + "\n")
        return record

    def write_meta(self, meta: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        merged = {**self.meta(), **meta}
        self.meta_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2, default=_jsonable) + "\n")

    # ---- reading
    def meta(self) -> dict[str, Any]:
        if self.meta_path.is_file():
            return json.loads(self.meta_path.read_text())
        return {}

    def records(self, kind: str | None = None) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        out = []
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if kind is None or rec.get("kind", "config") == kind:
                    out.append(rec)
        return out

    def frame(self, space: ConfigSpace | None = None, session: str | None = None) -> pd.DataFrame:
        """One row per measured config (status ok or failed); see `flatten` for the columns."""
        rows = [flatten(r) for r in self.records("config") if session is None or r.get("session") == session]
        df = pd.DataFrame(rows)
        if space is not None and len(df):
            for knob in space.knobs:  # restore declared value types (JSON keeps them, CSV would not)
                if knob.name in df:
                    lookup = {str(v): v for v in knob.values}
                    df[knob.name] = df[knob.name].map(lambda v, lk=lookup: lk.get(str(v), v))
        return df


def flatten(rec: dict[str, Any]) -> dict[str, Any]:
    """Flat row used for modelling and tables."""
    row: dict[str, Any] = {
        "id": rec.get("id"),
        "key": rec.get("key"),
        "status": rec.get("status", "ok"),
        "session": rec.get("session"),
        "ts": rec.get("ts"),
        **(rec.get("config") or {}),
    }
    lat = rec.get("latency_ms") or {}
    for stage, stats in (lat.get("stages") or {}).items():
        row[f"{stage}_ms"] = stats["p50"]
    if "staged_total" in lat:
        row["staged_ms"] = lat["staged_total"]["p50"]
    if "e2e" in lat:
        row["e2e_p50"] = lat["e2e"]["p50"]
        row["e2e_p95"] = lat["e2e"]["p95"]
        row["e2e_mean"] = lat["e2e"]["mean"]
        row["e2e_std"] = lat["e2e"]["std"]
    mem = rec.get("memory_gb") or {}
    row["mem_gb"] = mem.get("peak_alloc")
    row["mem_reserved_gb"] = mem.get("peak_reserved")
    row["weights_gb"] = mem.get("weights")
    q = rec.get("quality") or {}
    row["rmse"] = q.get("rmse")
    row["rmse_exec"] = q.get("rmse_exec")
    row["max_abs"] = q.get("max_abs")
    cost = rec.get("cost_s") or {}
    for k in ("setup", "compile_cold", "first_call", "warmup", "measure", "quality"):
        row[f"{k}_s"] = cost.get(k)
    row["other_gpu_mb"] = (rec.get("env") or {}).get("other_gpu_mb")
    stab = rec.get("stability") or {}
    row["stable"] = stab.get("stable")
    row["e2e_blocks"] = stab.get("e2e_blocks")
    row["staged_consistent"] = stab.get("staged_consistent")
    return row


def latest_ok(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the last successful measurement of every config key."""
    if not len(df):
        return df
    ok = df[df["status"] == "ok"]
    return ok.drop_duplicates("key", keep="last").reset_index(drop=True)


def _jsonable(obj: Any) -> Any:
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    with Path(path).open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=_jsonable) + "\n")
