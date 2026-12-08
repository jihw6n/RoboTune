"""Search benchmark on a config space too large to measure exhaustively.

The exhaustive table of the basic space (1,008 configs) lets every search strategy be replayed for
free. The staged space has 69,984 configs, so here a config is measured on the GPU the first time any
run asks for it and answered from the store afterwards. Runs stop at the first goal-meeting config;
the number of measurements a run needed does not depend on which of them were already in the store.

    uv run python scripts/bench_on_demand.py --goals report --seeds 10      # hours of GPU time, resumable
    uv run python scripts/bench_on_demand.py --summary                      # table of what has finished

What a trial "costs" is taken from the stored measurement (setup + warm-up incl. compilation the first
time a run opens that setup). Those seconds depend on what the compile cache held when the config was
first measured, so only the number of measurements is reported, not the search time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from robotune.adapters import feature_fn_for  # noqa: E402
from robotune.analysis import DEFAULT_SCENARIOS  # noqa: E402
from robotune.benchmark import Scenario, make_strategy  # noqa: E402
from robotune.env import load_env_file  # noqa: E402
from robotune.profiler import Protocol  # noqa: E402
from robotune.runner import Runner  # noqa: E402
from robotune.store import MeasurementStore, flatten  # noqa: E402
from robotune.tuner import Goal, run_tuning  # noqa: E402

#: Untimed calls before timing starts: three passes over the 8 evaluation observations. A stage replayed
#: as a CUDA graph needs three calls per input shape (run, record, replay), and with `lang_pad=longest`
#: every instruction length is its own shape. With fewer calls the recording lands inside the timed
#: window and shows up as a p95 of several hundred ms that the steady state does not have.
WARMUP_CALLS = 24

#: Goals for trying things out; nothing is reported on them (the reported goals are S1-S8).
DEV_SCENARIOS = (
    Scenario("D1", Goal(latency_ms=28.0, quality_rmse=0.02)),
    Scenario("D2", Goal(latency_ms=45.0, quality_rmse=0.004)),
    Scenario("D3", Goal(latency_ms=22.0, memory_gb=1.3, quality_rmse=0.015)),
    Scenario("D4", Goal(latency_ms=18.0, quality_rmse=0.04)),
    Scenario("D5", Goal(latency_ms=24.0, memory_gb=1.0, quality_rmse=0.006)),
    Scenario("D6", Goal(latency_ms=15.0, memory_gb=1.0, quality_rmse=0.04)),
    Scenario("D7", Goal(latency_ms=17.0, memory_gb=1.0, quality_rmse=0.02)),
)


class OnDemandOracle:
    """Answers from the store; measures on the device what the store does not have yet."""

    def __init__(self, runner: Runner, restart_every: int = 12, log=print):
        self.runner, self.space, self.log = runner, runner.space, log
        self.restart_every = restart_every
        self.rows: dict[str, dict] = {}
        self.open_cost: dict[str, float] = {}
        for rec in runner.store.records("config"):
            self._remember(flatten(rec), rec.get("error"))
        self.live = 0
        self._seen: set[str] = set()

    def _remember(self, row: dict, error=None) -> None:
        row["error"] = error
        old = self.rows.get(row["key"])
        if old is None or row["status"] == "ok" or old["status"] != "ok":
            self.rows[row["key"]] = row
        if row["status"] == "ok":
            lk = self.space.load_key(row)
            cost = float(row.get("setup_s") or 0.0) + float(row.get("warmup_s") or 0.0)
            self.open_cost[lk] = max(self.open_cost.get(lk, 0.0), cost)

    def reset(self) -> None:
        self._seen.clear()
        self.live_in_run = 0

    def measure(self, configs):
        out = []
        for c in configs:
            key = self.space.key(c)
            if key not in self.rows:
                fresh = self.live % self.restart_every == 0  # a new process now and then, as in the sweep
                rec = self.runner.measure([c], fresh_per_group=fresh)[0]
                self._remember(flatten(rec), rec.get("error"))
                self.live += 1
                self.live_in_run += 1
            row = dict(self.rows[key])
            cost = sum(float(row.get(k) or 0.0) for k in ("measure_s", "quality_s")) + 0.5
            lk = self.space.load_key(c)
            if lk not in self._seen:
                self._seen.add(lk)
                cost += self.open_cost.get(lk, float(row.get("setup_s") or 0.0))
            row["trial_cost_s"] = cost
            out.append(row)
        return out


def summary(runs: pd.DataFrame, budget: int) -> str:
    def agg(g: pd.DataFrame) -> pd.Series:
        t = g["first_feasible"].fillna(math.inf)
        return pd.Series(
            {
                "runs": len(g),
                "found": float(np.isfinite(t).mean()),
                "trials_median": float(np.median(t)),
                "trials_p25": float(np.percentile(t, 25)),
                "trials_p75": float(np.percentile(t, 75)),
                "within_10": float((t <= 10).mean()),
                "setups_median": float(np.median(g["setups_opened"])),
                "compiled_median": float(np.median(g["compiled_opened"])),
            }
        )

    per = runs.groupby(["scenario", "strategy"]).apply(agg).round(2)
    pooled = runs.groupby("strategy").apply(agg).round(2)
    return f"{per.to_string()}\n\npooled over goals (budget {budget})\n{pooled.to_string()}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/smolvla-libero_rtx-a6000-staged")
    ap.add_argument("--variant", default="staged")
    ap.add_argument("--goals", choices=("report", "dev"), default="report")
    ap.add_argument("--scenarios", nargs="*", help="subset of goal names")
    ap.add_argument("--strategies", nargs="+", default=["robotune", "ofat"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--out", default=None, help="runs file (default: <data>/runs_<goals>.jsonl)")
    ap.add_argument("--summary", action="store_true", help="print the table of finished runs and exit")
    args = ap.parse_args()

    load_env_file()
    out = Path(args.out or Path(args.data) / f"runs_{args.goals}.jsonl")
    done_rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()] if out.is_file() else []
    if args.summary:
        print(summary(pd.DataFrame(done_rows), args.budget) if done_rows else "no finished runs")
        return 0
    done = {(r["scenario"], r["strategy"], r["seed"]) for r in done_rows if r["budget"] == args.budget}

    scenarios = [s for s in (DEFAULT_SCENARIOS if args.goals == "report" else DEV_SCENARIOS) if not args.scenarios or s.name in args.scenarios]
    store = MeasurementStore(args.data)
    runner = Runner("smolvla", {"variant": args.variant}, store=store, protocol=Protocol(n_warmup=WARMUP_CALLS), session=f"ondemand-{args.goals}")
    desc = runner.worker().ready["describe"]  # also writes the store's meta (space, model, hardware)
    stages = tuple(runner.worker().ready["stages"])
    feature_fn = feature_fn_for("smolvla", desc)
    oracle = OnDemandOracle(runner)
    space = runner.space
    print(f"space: {len(space)} configs, {len(space.knobs)} knobs; store has {len(oracle.rows)} measured configs", flush=True)

    t_all = time.time()
    jobs = [(seed, sc, st) for seed in range(args.seed_start, args.seed_start + args.seeds) for sc in scenarios for st in args.strategies]
    for n, (seed, sc, st) in enumerate(jobs):
        if (sc.name, st, seed) in done:
            continue
        oracle.reset()
        t0 = time.time()
        res = run_tuning(space, oracle, make_strategy(st, feature_fn, stages), sc.goal, budget=args.budget, seed=seed, stop_at_first_feasible=True)
        setups = {space.load_key(h) for h in res.history}
        row = {
            "scenario": sc.name,
            "strategy": st,
            "seed": seed,
            "budget": args.budget,
            "trials": res.trials,
            "first_feasible": res.first_feasible_at,
            "failed_trials": sum(h.get("status", "ok") != "ok" for h in res.history),
            "setups_opened": len(setups),
            "compiled_opened": sum("reduce-overhead" in lk or "=default" in lk for lk in setups),
            "cost_s": res.cost_s(),
            "measured_live": oracle.live_in_run,
            "wall_s": time.time() - t0,
            "keys": [h["key"] for h in res.history],
            "best": {k: res.best.get(k) for k in ("key", "e2e_p95", "mem_gb", "rmse")} if res.best else None,
        }
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[{n + 1}/{len(jobs)}] {sc.name} {st:9s} seed {seed}: first feasible at {res.first_feasible_at} of {res.trials} trials, "
            f"{oracle.live_in_run} measured now, {row['wall_s']:.0f}s (store {len(oracle.rows)}, total {(time.time() - t_all) / 60:.0f} min)",
            flush=True,
        )
    runner.close()
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    print("\n" + summary(pd.DataFrame(rows), args.budget))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
