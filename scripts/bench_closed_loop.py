"""Search benchmark where one measurement is expensive: quality is the task success rate in the simulator.

Space: the six execution knobs of the basic space plus `n_action_steps` (how many actions of a chunk
are executed before the robot observes and plans again), 5,040 configs.

What a trial measures
* latency, memory and the stage times of the execution config: read from the exhaustive table of the
  basic space (they do not depend on `n_action_steps`);
* reaction time = n_action_steps / 20 Hz + p95 latency: the worst-case age of the observation behind
  an executed action. This is the "latency" the goal limits;
* failure rate over 30 fixed LIBERO episodes (10 tasks x 3 initial states), run in the simulator with
  that config. An inference slower than one control period (50 ms) blocks the robot for the extra
  ticks. This takes one to several minutes and is the "quality" the goal limits.

A config is evaluated in the simulator the first time any run asks for it and answered from the store
afterwards. Search time is accounted from the measured seconds of each evaluation.

    uv run python scripts/bench_closed_loop.py --goals report --seeds 5     # hours of GPU time, resumable
    uv run python scripts/bench_closed_loop.py --summary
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

from robotune.adapters import feature_fn_for, make_adapter  # noqa: E402
from robotune.benchmark import Scenario, load_table, make_strategy  # noqa: E402
from robotune.closedloop import CONTROL_HZ, EnvPool, episode_set, pause_ticks, reaction_ms, rollout  # noqa: E402
from robotune.env import load_env_file  # noqa: E402
from robotune.tuner import Goal, run_tuning  # noqa: E402

STAGES = ("hold", "vision", "prefill", "action")


def fail_limit(success: float, n: int = 30) -> float:
    """Smoothed failure rate that corresponds to at least `success` of n episodes succeeding."""
    return (n - math.ceil(success * n - 1e-9) + 0.5) / (n + 1.0)


class ClosedLoopOracle:
    """Reaction time and memory from the measured table; success rate from the simulator, on demand."""

    def __init__(self, data_dir: str, basic_dir: str, suite: str, workers: int, log=print):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "evals.jsonl"
        table, _, self.basic = load_table(basic_dir)
        self.table = {r["key"]: r for r in table.to_dict("records")}
        self.suite, self.workers, self.log = suite, workers, log
        self.adapter, self.pool = None, None
        self.space = make_adapter("smolvla", variant="loop").space()
        self.episodes = episode_set(10, 3)
        self.evals: dict[str, dict] = {}
        if self.path.is_file():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.evals[rec["key"]] = rec
        self._opened: set[str] = set()
        self._current: str | None = None
        self.live_in_run = 0

    # ---- live evaluation
    def _ensure_live(self) -> None:
        if self.adapter is None:
            self.adapter = make_adapter("smolvla", variant="loop")
            self.adapter.load()
            self.pool = EnvPool(self.suite, workers=self.workers)
            meta = {"adapter": "smolvla", "adapter_kwargs": {"variant": "loop"}, "model": self.adapter.describe(), "suite": self.suite, "episodes": len(self.episodes), "control_hz": CONTROL_HZ}
            (self.dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    def describe(self) -> dict:
        meta = self.dir / "meta.json"
        if meta.is_file():
            return json.loads(meta.read_text())["model"]
        self._ensure_live()
        return self.adapter.describe()

    def _evaluate(self, cfg: dict) -> dict:
        self._ensure_live()
        ad, key, lk = self.adapter, self.space.key(cfg), self.space.load_key(cfg)
        base = self.table[self.basic.key({n: cfg[n] for n in self.basic.names})]
        hold = pause_ticks(base["e2e_p95"])
        rec = {"key": key, "config": cfg, "status": "ok", "hold_ticks": hold, "setup_s": 0.0, "warm_s": 0.0}
        try:
            if lk != self._current:
                t0 = time.perf_counter()
                self._current = None
                ad.setup(cfg)
                rec["setup_s"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                for i in range(3):  # compile / graph capture happens here, not inside the rollout
                    ad.infer(i, cfg)
                ad.synchronize()
                rec["warm_s"] = time.perf_counter() - t0
                self._current = lk
            out = rollout(ad, cfg, self.episodes, self.pool, hold_ticks=hold)
            rec.update({k: v for k, v in out.items() if k != "episodes"})
            rec["outcomes"] = [int(e["success"]) for e in out["episodes"]]
        except Exception as exc:  # noqa: BLE001 - a config that cannot run is a valid outcome
            self._current = None
            rec.update({"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        with self.path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    # ---- oracle interface
    def reset(self) -> None:
        self._opened.clear()
        self.live_in_run = 0

    def row(self, cfg: dict) -> dict:
        key = self.space.key(cfg)
        ev = self.evals[key]
        base = self.table[self.basic.key({n: cfg[n] for n in self.basic.names})]
        k = int(cfg["n_action_steps"])
        row = {**cfg, "key": key, "status": ev["status"], "error": ev.get("error")}
        if ev["status"] == "ok":
            row.update(
                hold_ms=k * 1000.0 / CONTROL_HZ,
                vision_ms=base["vision_ms"],
                prefill_ms=base["prefill_ms"],
                action_ms=base["action_ms"],
                e2e_p95=reaction_ms(k, base["e2e_p95"]),
                infer_p95=base["e2e_p95"],
                mem_gb=base["mem_gb"],
                rmse=ev["fail_rate"],  # the tuner's "quality" slot holds the smoothed failure rate here
                success=ev["success"],
            )
        return row

    def measure(self, configs):
        out = []
        for c in configs:
            key = self.space.key(c)
            if key not in self.evals:
                t0 = time.time()
                self.evals[key] = self._evaluate(c)
                self.live_in_run += 1
                ev = self.evals[key]
                self.log(f"    evaluated {key}: success {ev.get('success')} in {time.time() - t0:.0f}s (hold {ev.get('hold_ticks')}, {ev.get('n_infer')} inferences)")
            ev = self.evals[key]
            row = self.row(c)
            cost = float(ev.get("rollout_s") or 0.0)
            lk = self.space.load_key(c)
            if lk not in self._opened:  # a setup is applied and compiled once per run
                self._opened.add(lk)
                cost += float(ev.get("setup_s") or 0.0) + float(ev.get("warm_s") or 0.0)
            row["trial_cost_s"] = cost
            out.append(row)
        return out

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()


def summary(runs: pd.DataFrame) -> str:
    def agg(g: pd.DataFrame) -> pd.Series:
        t = g["first_feasible"].fillna(math.inf)
        found = np.isfinite(t)
        return pd.Series(
            {
                "runs": len(g),
                "found": float(found.mean()),
                "trials_median": float(np.median(t)),
                "minutes_median": float(np.median(np.where(found, g["cost_s"] / 60.0, math.inf))),
                "minutes_mean": float((g["cost_s"] / 60.0).mean()),
            }
        )

    per = runs.groupby(["scenario", "strategy"]).apply(agg).round(1)
    pooled = runs.groupby("strategy").apply(agg).round(1)
    return f"{per.to_string()}\n\npooled over goals\n{pooled.to_string()}"


def scenarios(which: str) -> list[Scenario]:
    # Reaction time in ms, peak memory in GB, and the share of the 30 episodes that must succeed.
    def goal(reaction: float, success: float, memory: float | None = None) -> Goal:
        return Goal(latency_ms=reaction, memory_gb=memory, quality_rmse=fail_limit(success))

    if which == "dev":  # for trying things out; nothing is reported on these
        return [Scenario("LD1", goal(560.0, 0.80)), Scenario("LD2", goal(280.0, 0.70, 1.0))]
    return [
        Scenario("L1", goal(550.0, 0.90), "반응 0.55초 · 성공률 ≥ 90 %"),
        Scenario("L2", goal(300.0, 0.90), "반응 0.30초 · 성공률 ≥ 90 %"),
        Scenario("L3", goal(300.0, 0.90, 1.0), "반응 0.30초 · 1 GB · 성공률 ≥ 90 %"),
        Scenario("L4", goal(200.0, 0.80, 1.0), "반응 0.20초 · 1 GB · 성공률 ≥ 80 %"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/smolvla-libero_rtx-a6000-loop")
    ap.add_argument("--basic", default="data/smolvla-libero_rtx-a6000")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--goals", choices=("report", "dev"), default="report")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--strategies", nargs="+", default=["robotune", "ofat"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    load_env_file()
    out = Path(args.data) / f"runs_{args.goals}.jsonl"
    done_rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()] if out.is_file() else []
    if args.summary:
        print(summary(pd.DataFrame(done_rows)) if done_rows else "no finished runs")
        return 0
    done = {(r["scenario"], r["strategy"], r["seed"]) for r in done_rows if r["budget"] == args.budget}

    oracle = ClosedLoopOracle(args.data, args.basic, args.suite, args.workers)
    space = oracle.space
    feature_fn = feature_fn_for("smolvla", {**oracle.describe(), "space_variant": "loop"})
    todo = [s for s in scenarios(args.goals) if not args.scenarios or s.name in args.scenarios]
    print(f"space: {len(space)} configs, {len(space.knobs)} knobs; {len(oracle.evals)} configs already evaluated", flush=True)

    t_all = time.time()
    jobs = [(seed, sc, st) for seed in range(args.seed_start, args.seed_start + args.seeds) for sc in todo for st in args.strategies]
    for n, (seed, sc, st) in enumerate(jobs):
        if (sc.name, st, seed) in done:
            continue
        oracle.reset()
        res = run_tuning(space, oracle, make_strategy(st, feature_fn, STAGES), sc.goal, budget=args.budget, seed=seed, stop_at_first_feasible=True)
        row = {
            "scenario": sc.name,
            "strategy": st,
            "seed": seed,
            "budget": args.budget,
            "trials": res.trials,
            "first_feasible": res.first_feasible_at,
            "cost_s": res.cost_s(),
            "measured_live": oracle.live_in_run,
            "keys": [h["key"] for h in res.history],
            "costs": [round(float(h.get("trial_cost_s") or 0.0), 1) for h in res.history],
            "best": {k: res.best.get(k) for k in ("key", "e2e_p95", "infer_p95", "mem_gb", "success")} if res.best else None,
        }
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[{n + 1}/{len(jobs)}] {sc.name} {st:9s} seed {seed}: first feasible at {res.first_feasible_at} of {res.trials} trials, "
            f"search time {row['cost_s'] / 60:.1f} min, {oracle.live_in_run} evaluated now (store {len(oracle.evals)}, wall {(time.time() - t_all) / 60:.0f} min)",
            flush=True,
        )
    oracle.close()
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    print("\n" + summary(pd.DataFrame(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
