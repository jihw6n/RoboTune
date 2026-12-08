"""Shared fixtures. The synthetic table mimics the *shape* of real measurements so the search and
prediction logic can be tested without a GPU; it is never used as evidence about real models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from robotune.adapters import feature_fn_for, make_adapter


def synthetic_table(seed: int = 0, noise: float = 0.01) -> pd.DataFrame:
    space = make_adapter("smolvla").space()
    rng = np.random.default_rng(seed)
    rows = []
    for cfg in space.configs():
        base = cfg["precision"].removesuffix("_tf32")
        tf32 = cfg["precision"].endswith("_tf32")
        half = base in ("bf16", "fp16")
        compiled, graph = cfg["compile"] != "none", cfg["compile"] == "reduce-overhead"
        res = (cfg["image_size"] / 512) ** 2
        vision = (8.0 if half else (20.0 if tf32 else 32.0)) * res
        prefill = (2.5 if compiled else 6.5) * (0.9 if cfg["attn"] == "sdpa" else 1.0)
        step = 6.0 * (0.85 if cfg["attn"] == "sdpa" else 1.0) * (0.95 if cfg["kv_cache"] == "precomputed" else 1.0)
        step *= 0.22 if graph else (0.38 if compiled else 1.0)
        action = step * cfg["num_steps"]
        jitter = lambda: float(np.exp(rng.normal(0, noise)))  # noqa: E731
        vision, prefill, action = vision * jitter(), prefill * jitter(), action * jitter()
        e2e = (vision + prefill + action) * 1.01 * jitter()
        mem = (0.95 if half else (1.28 if base == "mixed" else 1.88)) * jitter()
        rmse = (0.72 if cfg["image_size"] != 512 else 0.0) + 0.11 / cfg["num_steps"] - 0.011 + (0.004 if half or base == "mixed" else 0.0003)
        rows.append(
            {
                **cfg,
                "key": space.key(cfg),
                "status": "ok",
                "vision_ms": vision,
                "prefill_ms": prefill,
                "action_ms": action,
                "staged_ms": vision + prefill + action,
                "e2e_p50": e2e * 0.99,
                "e2e_p95": e2e,
                "mem_gb": mem,
                "rmse": max(rmse, 1e-4) * jitter(),
                "setup_s": 1.0,
                "compile_cold_s": 20.0 if compiled else np.nan,
                "first_call_s": 4.0 if compiled else 0.1,
                "warmup_s": 0.6,
                "measure_s": e2e * 40 / 1e3,
                "quality_s": e2e * 8 / 1e3,
            }
        )
    table = pd.DataFrame(rows)
    table.attrs["default_key"] = space.key(space.default())
    return table


@pytest.fixture(scope="session")
def space():
    return make_adapter("smolvla").space()


@pytest.fixture(scope="session")
def feature_fn():
    return feature_fn_for("smolvla")


@pytest.fixture(scope="session")
def table():
    return synthetic_table()


def write_store(directory, table: pd.DataFrame, space) -> None:
    """Persist a flat table as nested measurement records (the on-disk format of a real sweep)."""
    from robotune.store import MeasurementStore

    store = MeasurementStore(directory)
    stat = lambda v: {"mean": v, "p50": v, "p95": v * 1.01, "min": v, "max": v, "std": 0.0}  # noqa: E731
    for r in table.to_dict("records"):
        store.append(
            {
                "kind": "config",
                "key": r["key"],
                "config": {n: r[n] for n in space.names},
                "status": "ok",
                "session": "synthetic",
                "latency_ms": {
                    "stages": {s: stat(r[f"{s}_ms"]) for s in ("vision", "prefill", "action")},
                    "staged_total": stat(r["staged_ms"]),
                    "e2e": {**stat(r["e2e_p50"]), "p95": r["e2e_p95"]},
                },
                "memory_gb": {"peak_alloc": r["mem_gb"], "peak_reserved": r["mem_gb"] * 1.1, "weights": r["mem_gb"] * 0.95},
                "quality": {"rmse": r["rmse"], "rmse_exec": r["rmse"], "max_abs": r["rmse"] * 4},
                "cost_s": {
                    "setup": r["setup_s"],
                    "first_call": r["first_call_s"],
                    "warmup": r["warmup_s"],
                    "measure": r["measure_s"],
                    "quality": r["quality_s"],
                    **({} if np.isnan(r["compile_cold_s"]) else {"compile_cold": r["compile_cold_s"]}),
                },
            }
        )
    store.write_meta(
        {
            "adapter": "smolvla",
            "adapter_kwargs": {},
            "stages": ["vision", "prefill", "action"],
            "model": {"model_id": "synthetic/smolvla", "params_m": 450.0},
            "hardware": {"gpu": "Synthetic GPU"},
            "software": {},
        }
    )


@pytest.fixture(scope="session")
def store_dir(tmp_path_factory, table, space):
    d = tmp_path_factory.mktemp("store")
    write_store(d, table, space)
    return str(d)
