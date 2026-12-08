"""Replay benchmark on an exhaustively measured table.

Because every config of the space has been measured once, search strategies can be compared
offline and exactly: each "trial" looks the real measurement up instead of re-running it. This is
how the questions the MVP has to answer are quantified:

* How accurate is the predictor after N measured configs?          -> `learning_curve`
* How many measurements until a config that meets the goal is found,
  compared with random search and one-factor-at-a-time tuning?     -> `run_benchmark`
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .adapters import feature_fn_for, make_adapter
from .predictor import Predictor, PredictorConfig, evaluate
from .store import MeasurementStore, latest_ok
from .tuner import Goal, ModelGuided, OneFactorAtATime, RandomSearch, ReplayOracle, Strategy, run_tuning

CHECKPOINTS = (5, 10, 15, 20, 30, 40, 60)


@dataclass(frozen=True)
class Scenario:
    name: str
    goal: Goal
    label: str = ""

    def stats(self, table: pd.DataFrame) -> dict[str, Any]:
        rows = table.to_dict("records")
        feas = [r for r in rows if self.goal.feasible(r)]
        best = min(feas, key=self.goal.objective_value) if feas else None
        return {
            "scenario": self.name,
            "label": self.label or self.goal.describe(),
            **{f"limit_{k}": v for k, v in self.goal.limits().items()},
            "n_feasible": len(feas),
            "frac_feasible": len(feas) / max(len(rows), 1),
            "optimum": self.goal.objective_value(best) if best else math.nan,
            "optimum_key": best["key"] if best else None,
            "default_feasible": any(r["key"] == _default_key(table) for r in feas),
        }


_DEFAULT_KEYS: dict[int, str] = {}


def _default_key(table: pd.DataFrame) -> str:
    return table.attrs.get("default_key", "")


def load_table(data_dir: str) -> tuple[pd.DataFrame, MeasurementStore, Any]:
    """Latest successful measurement of every config, with the space it belongs to."""
    store = MeasurementStore(data_dir)
    meta = store.meta()
    adapter = make_adapter(meta.get("adapter", "smolvla"), **meta.get("adapter_kwargs", {}))
    space = adapter.space()
    table = latest_ok(store.frame(space))
    table.attrs["default_key"] = space.key(space.default())
    return table, store, space


def make_strategy(name: str, feature_fn, stages: Sequence[str], predictor_config: PredictorConfig | None = None, n_init: int = 4) -> Strategy:
    if name == "random":
        return RandomSearch()
    if name == "ofat":
        return OneFactorAtATime()
    if name.startswith("robotune"):
        cfg = predictor_config or PredictorConfig()
        if name == "robotune-mono":  # ablation: one latency model instead of stage-wise models
            cfg = PredictorConfig(**{**asdict(cfg), "structured": False})
        extra = {"cost_aware": 0.0} if name == "robotune-nocost" else {}  # ablation: ignore what a trial costs
        return ModelGuided(feature_fn=feature_fn, stages=tuple(stages), predictor_config=cfg, n_init=n_init, name=name, **extra)
    raise KeyError(name)


# ---------------------------------------------------------------------------------------------- search benchmark
_CTX: dict[str, Any] = {}


def _context(data_dir: str) -> dict[str, Any]:
    if _CTX.get("dir") != data_dir:
        table, store, space = load_table(data_dir)
        meta = store.meta()
        _CTX.update(
            dir=data_dir,
            table=table,
            space=space,
            stages=tuple(meta.get("stages", ("vision", "prefill", "action"))),
            feature_fn=feature_fn_for(meta.get("adapter", "smolvla"), meta.get("model")),
        )
    return _CTX


def _one_run(job: tuple) -> dict[str, Any]:
    data_dir, scenario, strategy_name, seed, budget, pcfg, n_init = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = _context(data_dir)
    oracle = ReplayOracle(ctx["table"], ctx["space"])
    strategy = make_strategy(strategy_name, ctx["feature_fn"], ctx["stages"], pcfg, n_init)
    res = run_tuning(ctx["space"], oracle, strategy, scenario.goal, budget=budget, seed=seed)
    curve = res.best_curve()
    out: dict[str, Any] = {
        "scenario": scenario.name,
        "strategy": strategy_name,
        "seed": seed,
        "trials": res.trials,
        "first_feasible": res.first_feasible_at if res.first_feasible_at is not None else math.nan,
        "cost_to_first_s": res.cost_s(res.first_feasible_at) if res.first_feasible_at is not None else math.nan,
        "cost_to_first_warm_s": res.cost_s(res.first_feasible_at, "trial_cost_warm_s") if res.first_feasible_at is not None else math.nan,
        "cost_total_s": res.cost_s(),
        "final_best": curve[-1] if curve else math.inf,
        "best_key": res.best["key"] if res.best else None,
    }
    for k in CHECKPOINTS:
        if k <= budget:
            out[f"best_at_{k}"] = curve[min(k, len(curve)) - 1] if curve else math.inf
    out["curve"] = curve
    return out


def run_benchmark(
    data_dir: str,
    scenarios: Sequence[Scenario],
    strategies: Sequence[str] = ("robotune", "ofat", "random"),
    seeds: Iterable[int] = range(20),
    budget: int = 60,
    n_jobs: int = 16,
    predictor_config: PredictorConfig | None = None,
    n_init: int = 4,
) -> pd.DataFrame:
    jobs = [(data_dir, sc, st, seed, budget, predictor_config, n_init) for sc in scenarios for st in strategies for seed in seeds]
    if n_jobs <= 1:
        rows = [_one_run(j) for j in jobs]
    else:
        with ProcessPoolExecutor(n_jobs) as pool:
            rows = list(pool.map(_one_run, jobs, chunksize=1))
    return pd.DataFrame(rows)


def summarize_benchmark(runs: pd.DataFrame, table: pd.DataFrame, scenarios: Sequence[Scenario], budget: int) -> pd.DataFrame:
    """One row per (scenario, strategy): how fast a goal-meeting config is found and how good it is."""
    stats = {s.name: s.stats(table) for s in scenarios}
    rows = []
    for (scenario, strategy), g in runs.groupby(["scenario", "strategy"], sort=False):
        st = stats[scenario]
        ff = g["first_feasible"]
        found = ff.notna()
        censored = ff.fillna(budget + 1)  # not found within the budget counts as "more than budget"
        row = {
            "scenario": scenario,
            "strategy": strategy,
            "runs": len(g),
            "success_rate": float(found.mean()),
            "trials_median": float(censored.median()),
            "trials_mean": float(censored.mean()),
            "trials_p25": float(censored.quantile(0.25)),
            "trials_p75": float(censored.quantile(0.75)),
            "cost_median_s": float(g["cost_to_first_s"].median()) if found.any() else math.nan,
            "cost_median_warm_s": float(g["cost_to_first_warm_s"].median()) if found.any() and "cost_to_first_warm_s" in g else math.nan,
            "frac_feasible": st["frac_feasible"],
            "n_feasible": st["n_feasible"],
            "optimum": st["optimum"],
        }
        for k in CHECKPOINTS:
            col = f"best_at_{k}"
            if col in g:
                ratio = g[col] / st["optimum"]
                row[f"gap_at_{k}"] = float(ratio.replace(np.inf, np.nan).median() - 1.0) if ratio.notna().any() else math.nan
                row[f"found_at_{k}"] = float(np.isfinite(g[col]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- predictor accuracy
VARIANTS: dict[str, dict[str, Any]] = {
    "stage-wise": {"structured": True},  # the shipped predictor
    "monolithic": {"structured": False},  # ablation: one latency model instead of one per stage
    "stage-wise, trees only": {"structured": True, "base": "none"},
    "stage-wise, linear only": {"structured": True, "base": "ridge", "trees": False},
    "stage-wise, linear + trees": {"structured": True, "base": "ridge"},
}


def _one_fit(job: tuple) -> dict[str, Any]:
    data_dir, variant, n, rep, n_members = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = _context(data_dir)
    table = ctx["table"]
    rng = np.random.default_rng(1000 * rep + n)
    idx = rng.permutation(len(table))
    train, test = table.iloc[idx[:n]], table.iloc[idx[n:]]
    cfg = PredictorConfig(n_members=n_members, seed=rep, **VARIANTS[variant])
    model = Predictor(ctx["space"], ctx["feature_fn"], ctx["stages"], cfg).fit(train)
    pred = model.predict(test[list(ctx["space"].names)].to_dict("records"))
    metrics = evaluate(pred, test.reset_index(drop=True))
    # how well calibrated is the 80 % interval of the latency prediction?
    t = test["e2e_p95"].to_numpy()
    metrics["latency_cover80"] = float(((t >= pred["e2e_p95_lo"].to_numpy()) & (t <= pred["e2e_p95_hi"].to_numpy())).mean())
    return {"variant": variant, "n_train": n, "rep": rep, **metrics}


def learning_curve(data_dir: str, sizes: Sequence[int] = (8, 16, 32, 64, 128, 256, 504), repeats: int = 10, variants: Sequence[str] | None = None, n_jobs: int = 16, n_members: int = 4) -> pd.DataFrame:
    """Held-out prediction error as a function of how many configs have been measured."""
    variants = list(variants or VARIANTS)
    jobs = [(data_dir, v, n, rep, n_members) for v in variants for n in sizes for rep in range(repeats)]
    if n_jobs <= 1:
        rows = [_one_fit(j) for j in jobs]
    else:
        with ProcessPoolExecutor(n_jobs) as pool:
            rows = list(pool.map(_one_fit, jobs, chunksize=2))
    return pd.DataFrame(rows)
