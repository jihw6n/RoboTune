"""Why does RoboTune need half the measurements of one-factor-at-a-time search but not half the machine time?

Replays the strategies on the measured table until the first goal-meeting config and counts, per run,
how many trials had to open a setup that was never tried before (and so pay for applying it, and for
compiling it when `compile` is on) versus trials that reuse a setup already built in that run.

Run (CPU only, about a minute):

    uv run python scripts/check_new_setups.py

Result on the RTX A6000 table (S3, S5, S7 x 10 seeds, 2026-12-01), trials / new compiled setups:
RoboTune 8.7 / 4.5, RoboTune without cost-awareness 7.9 / 4.7, one-factor-at-a-time 14.8 / 5.1.
A new compiled setup costs 16 s (median) while a measurement itself takes about 2 s, so with an empty
compile cache every strategy pays for four to five compilations and the extra one-factor-at-a-time
trials are cheap ones. With a warm cache that cost disappears and time follows the number of trials.
"""

from __future__ import annotations

import argparse
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import pandas as pd  # noqa: E402

from robotune.adapters import feature_fn_for  # noqa: E402
from robotune.analysis import DEFAULT_SCENARIOS  # noqa: E402
from robotune.benchmark import load_table, make_strategy  # noqa: E402
from robotune.tuner import ReplayOracle, run_tuning  # noqa: E402


def one_run(job: tuple[str, str, str, int, int]) -> dict:
    data_dir, scenario_name, strategy_name, seed, budget = job
    table, store, space = load_table(data_dir)
    meta = store.meta()
    scenario = next(s for s in DEFAULT_SCENARIOS if s.name == scenario_name)
    feature_fn = feature_fn_for(meta.get("adapter", "smolvla"), meta.get("model"))
    strategy = make_strategy(strategy_name, feature_fn, tuple(meta.get("stages", ("vision", "prefill", "action"))))
    result = run_tuning(space, ReplayOracle(table, space), strategy, scenario.goal, budget=budget, seed=seed, stop_at_first_feasible=True)
    seen: set[str] = set()
    new_compiled = new_plain = 0
    for row in result.history:
        load_key = space.load_key({name: row[name] for name in space.names})
        if load_key in seen:
            continue
        seen.add(load_key)
        if row["compile"] != "none":
            new_compiled += 1
        else:
            new_plain += 1
    trials = len(result.history)
    return {
        "scenario": scenario_name,
        "strategy": strategy_name,
        "seed": seed,
        "trials": trials,
        "new_compiled_setups": new_compiled,
        "new_uncompiled_setups": new_plain,
        "reused_setups": trials - new_compiled - new_plain,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/smolvla-libero_rtx-a6000")
    ap.add_argument("--scenarios", nargs="+", default=["S3", "S5", "S7"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    jobs = [(args.data, sc, st, seed, args.budget) for sc in args.scenarios for st in ("robotune", "robotune-nocost", "ofat") for seed in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = pd.DataFrame(list(pool.map(one_run, jobs)))
    cols = ["trials", "new_compiled_setups", "new_uncompiled_setups", "reused_setups"]
    print(runs.groupby(["scenario", "strategy"])[cols].mean().round(1).to_string())
    print()
    print(runs.groupby("strategy")[cols].mean().round(1).to_string())

    table, _, space = load_table(args.data)
    cost = pd.Series(ReplayOracle(table, space).group_cost)
    compiled = cost[["compile=none" not in key for key in cost.index]]
    measure = table["warmup_s"].fillna(0) + table["measure_s"].fillna(0) + table["quality_s"].fillna(0)
    print(f"\nopening a new compiled setup: median {compiled.median():.1f} s (quartiles {compiled.quantile(0.25):.1f}-{compiled.quantile(0.75):.1f} s)")
    print(f"one measurement (warm-up + timing + output check): median {measure.median():.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
