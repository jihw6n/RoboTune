"""Turns a measured dataset into the numbers the report shows (`robotune bench`)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from .adapters import feature_fn_for
from .benchmark import Scenario, learning_curve, load_table, run_benchmark, summarize_benchmark
from .session import TuningSession
from .store import MeasurementStore, latest_ok
from .tuner import Goal, ReplayOracle
from .util import jsonable

#: Deployment goals used to compare search strategies. Each is a control-rate requirement
#: (latency), optionally a memory budget, and how far the output may drift from the reference.
DEFAULT_SCENARIOS: tuple[Scenario, ...] = (
    Scenario("S1", Goal(latency_ms=50.0, quality_rmse=0.01), "20 Hz · 편차 ≤ 0.01"),
    Scenario("S2", Goal(latency_ms=33.3, quality_rmse=0.03), "30 Hz · 편차 ≤ 0.03"),
    Scenario("S3", Goal(latency_ms=33.3, quality_rmse=0.01), "30 Hz · 편차 ≤ 0.01"),
    Scenario("S4", Goal(latency_ms=33.3, memory_gb=1.0, quality_rmse=0.01), "30 Hz · 1 GB · 편차 ≤ 0.01"),
    Scenario("S5", Goal(latency_ms=25.0, quality_rmse=0.01), "40 Hz · 편차 ≤ 0.01"),
    Scenario("S6", Goal(latency_ms=20.0, quality_rmse=0.03), "50 Hz · 편차 ≤ 0.03"),
    Scenario("S7", Goal(latency_ms=20.0, memory_gb=1.0, quality_rmse=0.01), "50 Hz · 1 GB · 편차 ≤ 0.01"),
    Scenario("S8", Goal(latency_ms=16.0, memory_gb=1.0, quality_rmse=0.03), "60 Hz · 1 GB · 편차 ≤ 0.03"),
)

STRATEGY_LABELS = {
    "robotune": "RoboTune (예측 기반 추천)",
    "robotune-mono": "RoboTune, 단계 구분 없는 예측기",
    "ofat": "하나씩 바꿔 보기 (수작업 방식)",
    "random": "무작위 탐색",
}


def _row(table: pd.DataFrame, key: str) -> dict[str, Any] | None:
    hit = table[table["key"] == key]
    return hit.iloc[0].to_dict() if len(hit) else None


def dataset_summary(data_dir: str) -> dict[str, Any]:
    """Headline facts of the measured dataset: baselines, extremes, knob effects, measurement cost."""
    table, store, space = load_table(data_dir)
    meta = store.meta()
    stages = list(meta.get("stages", ("vision", "prefill", "action")))
    default, reference = _row(table, space.key(space.default())), _row(table, space.key(space.reference()))
    stock = next(iter(store.records("stock")[::-1]), None)
    all_cfg = store.frame(space)
    cols = ["key", *space.names, *[f"{s}_ms" for s in stages], "e2e_p50", "e2e_p95", "mem_gb", "rmse"]

    def pick(row: dict | None) -> dict | None:
        return {c: (None if isinstance(row[c], float) and math.isnan(row[c]) else row[c]) for c in cols} if row else None

    # paired knob effects: same config except one knob, value vs the knob's default
    effects = []
    idx = table.set_index("key")
    for knob in space.knobs:
        for value in knob.values:
            if value == knob.default:
                continue
            ratios_lat, ratios_mem, d_q = [], [], []
            for cfg in space.configs():
                if cfg[knob.name] != knob.default:
                    continue
                a, b = space.key(cfg), space.key({**cfg, knob.name: value})
                if a in idx.index and b in idx.index:
                    ratios_lat.append(idx.at[b, "e2e_p95"] / idx.at[a, "e2e_p95"])
                    ratios_mem.append(idx.at[b, "mem_gb"] / idx.at[a, "mem_gb"])
                    if idx.at[a, "rmse"] <= 0.1:  # only where the base output is intact; otherwise the change is masked
                        d_q.append(idx.at[b, "rmse"] - idx.at[a, "rmse"])
            if ratios_lat:
                effects.append(
                    {
                        "knob": knob.name,
                        "label": knob.label or knob.name,
                        "value": value,
                        "value_label": knob.value_labels.get(value, str(value)),
                        "default": knob.default,
                        "n_pairs": len(ratios_lat),
                        "latency_ratio_median": float(np.median(ratios_lat)),
                        "latency_ratio_min": float(np.min(ratios_lat)),
                        "latency_ratio_max": float(np.max(ratios_lat)),
                        "memory_ratio_median": float(np.median(ratios_mem)),
                        "rmse_delta_median": float(np.median(d_q)) if d_q else math.nan,
                    }
                )

    # run-to-run repeatability: configs measured again later, in fresh processes (`robotune repeat`)
    noise = None
    rep = latest_ok(MeasurementStore(Path(data_dir) / "repeats").frame(space))
    if len(rep):
        both = rep.merge(table[["key", "e2e_p95", "e2e_p50", "mem_gb", "rmse"]], on="key", suffixes=("_b", "_a"))
        rel = lambda c: (both[f"{c}_a"] - both[f"{c}_b"]).abs() / ((both[f"{c}_a"] + both[f"{c}_b"]) / 2)  # noqa: E731
        noise = {
            "n_configs": int(len(both)),
            "latency_spread_median_pct": float(rel("e2e_p95").median() * 100),
            "latency_spread_p90_pct": float(rel("e2e_p95").quantile(0.9) * 100),
            "latency_spread_max_pct": float(rel("e2e_p95").max() * 100),
            "latency_p50_spread_median_pct": float(rel("e2e_p50").median() * 100),
            "memory_spread_max_pct": float(rel("mem_gb").max() * 100),
            "rmse_abs_diff_max": float((both["rmse_a"] - both["rmse_b"]).abs().max()),
        }

    sweep_cost = float(table[["measure_s", "quality_s", "warmup_s"]].sum().sum())
    group_setup = table.groupby(table.apply(lambda r: space.load_key(r), axis=1)).agg(setup=("setup_s", "max"), cold=("compile_cold_s", "max"), first=("first_call_s", "max"))
    cold_total = float((group_setup["setup"] + group_setup["cold"].fillna(group_setup["first"])).sum())
    fastest = table.sort_values("e2e_p95").iloc[0].to_dict()
    lossless = table[table["rmse"] <= 0.005].sort_values("e2e_p95")
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "model": meta.get("model", {}),
        "hardware": meta.get("hardware", {}),
        "software": meta.get("software", {}),
        "stages": stages,
        "space": space.describe(),
        "space_size": len(space),
        "n_measured": int(len(table)),
        "n_failed": int((all_cfg["status"] != "ok").sum()),
        "n_unstable": int((~table["stable"].fillna(True).astype(bool)).sum()) if "stable" in table else 0,
        "n_setups": int(len(group_setup)),
        "stock": {"e2e_p50": stock["latency_ms"]["e2e"]["p50"], "e2e_p95": stock["latency_ms"]["e2e"]["p95"]} if stock else None,
        "default": pick(default),
        "reference": pick(reference),
        "fastest": pick(fastest),
        "fastest_lossless": pick(lossless.iloc[0].to_dict()) if len(lossless) else None,
        "ranges": {c: [float(table[c].min()), float(table[c].median()), float(table[c].max())] for c in ("e2e_p95", "mem_gb", "rmse")},
        "knob_effects": effects,
        "noise": noise,
        "exhaustive_cost_s": {"measure": sweep_cost, "setup_cold": cold_total, "total": sweep_cost + cold_total},
        "protocol": next((r.get("protocol") for r in store.records("config") if r.get("protocol")), None),
    }


def example_trace(data_dir: str, scenario: Scenario, budget: int = 20, seed: int = 0) -> dict[str, Any]:
    """One RoboTune run on a scenario, trial by trial, with the prediction made before each measurement."""
    table, store, space = load_table(data_dir)
    meta = store.meta()
    session = TuningSession(space, feature_fn_for(meta.get("adapter", "smolvla"), meta.get("model")), tuple(meta["stages"]), ReplayOracle(table, space), goal=scenario.goal, seed=seed)
    for _ in range(budget):
        if session.step() is None or session.should_stop(patience=6):
            break
    return {"scenario": scenario.name, "label": scenario.label, **session.summary()}


def run_all(
    data_dir: str,
    out_dir: str,
    scenarios: Sequence[Scenario] = DEFAULT_SCENARIOS,
    strategies: Sequence[str] = ("robotune", "ofat", "random"),
    seeds: int = 20,
    budget: int = 40,
    n_jobs: int = 16,
    curve_repeats: int = 10,
    curve_sizes: Sequence[int] | None = None,
    curve_variants: Sequence[str] | None = None,
    ablation: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table, store, space = load_table(data_dir)

    t0 = time.time()
    summary = dataset_summary(data_dir)
    (out / "summary.json").write_text(json.dumps(jsonable(summary), ensure_ascii=False, indent=1))
    log(f"summary: {summary['n_measured']} configs, default p95 {summary['default']['e2e_p95']:.1f} ms, fastest {summary['fastest']['e2e_p95']:.1f} ms")

    sizes = list(curve_sizes or [n for n in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256) if n < len(table) * 0.6])
    curve = learning_curve(data_dir, sizes=sizes, repeats=curve_repeats, variants=curve_variants, n_jobs=n_jobs)
    curve.to_csv(out / "learning_curve.csv", index=False)
    log(f"learning curve done ({time.time() - t0:.0f}s)")

    stats = [s.stats(table) for s in scenarios]
    usable = [s for s, st in zip(scenarios, stats) if st["n_feasible"] > 0]
    (out / "scenarios.json").write_text(json.dumps(jsonable(stats), ensure_ascii=False, indent=1))
    for st in stats:
        log(f"  {st['scenario']} {st['label']}: {st['n_feasible']} feasible ({st['frac_feasible'] * 100:.1f} %), optimum {st['optimum']:.2f}")

    runs = run_benchmark(data_dir, usable, strategies=strategies, seeds=range(seeds), budget=budget, n_jobs=n_jobs)
    if ablation:
        extra = run_benchmark(data_dir, usable, strategies=("robotune-mono", "robotune-nocost"), seeds=range(seeds), budget=budget, n_jobs=n_jobs)
        runs = pd.concat([runs, extra], ignore_index=True)
    curves = {}
    for (sc, st), g in runs.groupby(["scenario", "strategy"]):
        mat = np.array([list(c) + [c[-1]] * (budget - len(c)) for c in g["curve"]], dtype=float)  # [seeds, budget]
        med = np.median(mat, axis=0)  # inf while fewer than half of the seeds have found a feasible config
        curves[f"{sc}|{st}"] = med.tolist()
    (out / "benchmark_curves.json").write_text(json.dumps(jsonable(curves), indent=0))
    runs.drop(columns=["curve"]).to_csv(out / "benchmark_runs.csv", index=False)
    bench = summarize_benchmark(runs, table, usable, budget)
    bench.to_csv(out / "benchmark_summary.csv", index=False)
    log(f"search benchmark done ({time.time() - t0:.0f}s)")

    traces = [example_trace(data_dir, s) for s in usable]
    (out / "traces.json").write_text(json.dumps(jsonable(traces), ensure_ascii=False, indent=0))
    meta = {"seeds": seeds, "budget": budget, "strategies": list(runs["strategy"].unique()), "curve_repeats": curve_repeats, "elapsed_s": time.time() - t0}
    (out / "bench_meta.json").write_text(json.dumps(meta, indent=1))
    return {"summary": summary, "bench": bench, "curve": curve, "meta": meta}
