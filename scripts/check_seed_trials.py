"""Are RoboTune's seed trials luckier by design than random picks? (closed-loop space, no simulator needed)

RoboTune's trials 2-4 are chosen before any model exists and do not depend on the goal. This script
redraws them for many seeds and counts how often at least one of the three passes a goal's reaction
time and memory limits at image size 512 (every evaluated config at 384 failed the task), next to
three uniformly random picks. Reaction time and memory come from the exhaustive table of the basic
space, so nothing is run on the GPU.

    uv run python scripts/check_seed_trials.py --seeds 1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bench_closed_loop import STAGES, ClosedLoopOracle, scenarios

from robotune.adapters import feature_fn_for
from robotune.benchmark import make_strategy
from robotune.closedloop import reaction_ms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/smolvla-libero_rtx-a6000-loop")
    ap.add_argument("--basic", default="data/smolvla-libero_rtx-a6000")
    ap.add_argument("--seeds", type=int, default=1000)
    args = ap.parse_args()

    oracle = ClosedLoopOracle(args.data, args.basic, "libero_object", workers=1, log=lambda *a: None)
    space, goals = oracle.space, scenarios("report")
    feature_fn = feature_fn_for("smolvla", {**oracle.describe(), "space_variant": "loop"})

    def candidate(cfg: dict, goal) -> bool:
        base = oracle.table[oracle.basic.key({n: cfg[n] for n in oracle.basic.names})]
        fits = reaction_ms(int(cfg["n_action_steps"]), base["e2e_p95"]) <= goal.latency_ms
        return fits and (goal.memory_gb is None or base["mem_gb"] <= goal.memory_gb) and cfg["image_size"] == 512

    def first_trials(name: str, seed: int) -> list[dict]:
        strategy = make_strategy(name, feature_fn, STAGES)
        strategy.start(space, goals[0].goal, seed)
        history: list[dict] = []
        for _ in range(4):  # trial 1 is the default config
            cfg = strategy.propose(history)
            history.append({**cfg, "key": space.key(cfg), "status": "ok"})
        return history[1:]

    hits = {sc.name: {"robotune": 0, "random": 0} for sc in goals}
    for seed in range(args.seeds):
        for name in ("robotune", "random"):
            picks = first_trials(name, seed)
            for sc in goals:
                hits[sc.name][name] += any(candidate(c, sc.goal) for c in picks)

    print(f"share of {args.seeds} seeds where at least one of trials 2-4 passes the reaction and memory limits at image size 512")
    for sc in goals:
        h = hits[sc.name]
        print(f"  {sc.name}: RoboTune seed trials {100 * h['robotune'] / args.seeds:.0f} %, random {100 * h['random'] / args.seeds:.0f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
