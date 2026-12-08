import math

import numpy as np
import pytest

from robotune.tuner import Goal, ModelGuided, OneFactorAtATime, RandomSearch, ReplayOracle, run_tuning

STAGES = ("vision", "prefill", "action")


def test_goal_feasibility_and_violation():
    goal = Goal(latency_ms=30, memory_gb=1.0, quality_rmse=0.02)
    ok = {"status": "ok", "e2e_p95": 25.0, "mem_gb": 0.9, "rmse": 0.01}
    assert goal.feasible(ok) and goal.violation(ok) == 0
    slow = {**ok, "e2e_p95": 60.0}
    assert not goal.feasible(slow) and goal.violation(slow) == pytest.approx(math.log(2))
    assert goal.violation({**ok, "status": "failed"}) == math.inf
    assert Goal().feasible({"status": "ok"})  # no limits -> everything measured is feasible
    assert Goal.from_control(control_hz=30, actions_per_inference=1).latency_ms == pytest.approx(33.33, abs=0.01)


def test_replay_oracle_charges_setup_once_per_group(space, table):
    oracle = ReplayOracle(table, space)
    base = {**space.default(), "compile": "default"}
    a, b = oracle.measure([base, {**base, "num_steps": 4}])
    assert a["trial_cost_s"] > 20 and b["trial_cost_s"] < 5  # cold compile only on the first trial of the setup
    oracle.reset()
    assert oracle.measure([base])[0]["trial_cost_s"] > 20


def _first_feasible(space, table, strategy, goal, seeds, budget=80):
    out = []
    for seed in seeds:
        res = run_tuning(space, ReplayOracle(table, space), strategy, goal, budget=budget, seed=seed, stop_at_first_feasible=True)
        out.append(res.first_feasible_at or budget + 1)
    return out


def test_model_guided_finds_tight_goal_faster_than_baselines(space, feature_fn, table):
    goal = Goal(latency_ms=18, memory_gb=1.0, quality_rmse=0.03)
    frac = np.mean([goal.feasible(r) for r in table.to_dict("records")])
    assert 0 < frac < 0.05  # a needle: random search needs ~1/frac trials
    seeds = range(6)
    guided = _first_feasible(space, table, ModelGuided(feature_fn=feature_fn, stages=STAGES), goal, seeds)
    random = _first_feasible(space, table, RandomSearch(), goal, seeds)
    ofat = _first_feasible(space, table, OneFactorAtATime(), goal, seeds)
    assert np.median(guided) <= 12
    assert np.median(guided) < np.median(random)
    assert np.median(guided) <= np.median(ofat)


def test_all_strategies_start_from_the_default_and_never_repeat(space, feature_fn, table):
    goal = Goal(latency_ms=40)
    for strategy in (ModelGuided(feature_fn=feature_fn, stages=STAGES), RandomSearch(), OneFactorAtATime()):
        res = run_tuning(space, ReplayOracle(table, space), strategy, goal, budget=25, seed=1)
        keys = [h["key"] for h in res.history]
        assert keys[0] == space.key(space.default())
        assert len(set(keys)) == len(keys) == 25


def test_best_curve_is_monotone_and_matches_best(space, feature_fn, table):
    goal = Goal(latency_ms=50, quality_rmse=0.05)
    res = run_tuning(space, ReplayOracle(table, space), ModelGuided(feature_fn=feature_fn, stages=STAGES), goal, budget=20, seed=0)
    curve = res.best_curve()
    assert all(a >= b for a, b in zip(curve, curve[1:]))
    assert res.best is not None and curve[-1] == pytest.approx(res.best["e2e_p95"])
    assert res.first_feasible_at is not None and goal.feasible(res.history[res.first_feasible_at - 1])


def test_infeasible_goal_reports_no_feasible(space, feature_fn, table):
    goal = Goal(latency_ms=0.5)
    res = run_tuning(space, ReplayOracle(table, space), ModelGuided(feature_fn=feature_fn, stages=STAGES), goal, budget=10, seed=0)
    assert res.first_feasible_at is None and res.best is None and res.trials == 10


def test_seed_trials_cover_new_knob_values(space, feature_fn, table):
    strategy = ModelGuided(feature_fn=feature_fn, stages=STAGES, n_init=4)
    res = run_tuning(space, ReplayOracle(table, space), strategy, Goal(latency_ms=1.0), budget=4, seed=3)
    first4 = res.history
    assert len({h["precision"] for h in first4}) == 4  # a new precision in every seed trial
    for knob in ("attn", "kv_cache", "image_size"):
        assert len({h[knob] for h in first4}) == 2
    assert len({h["compile"] for h in first4}) == 3


def test_cost_aware_variant_learns_setup_cost_and_still_meets_the_goal(space, feature_fn, table):
    goal = Goal(latency_ms=18, memory_gb=1.0, quality_rmse=0.03)
    strategy = ModelGuided(feature_fn=feature_fn, stages=STAGES, cost_aware=1.0)
    res = run_tuning(space, ReplayOracle(table, space), strategy, goal, budget=60, seed=0, stop_at_first_feasible=True)
    assert res.first_feasible_at is not None

    opened = next(h for h in res.history if h["compile"] != "none")
    built = {space.load_key(h) for h in res.history}
    same_setup = {**{n: opened[n] for n in space.names}, "num_steps": next(v for v in space.knob("num_steps").values if v != opened["num_steps"])}
    new_setup = next(c for c in space.configs() if c["compile"] != "none" and space.load_key(c) not in built)
    cheap, costly = strategy.expected_cost(res.history, [same_setup, new_setup])
    assert cheap < 5 < costly  # re-measuring in a built setup vs. paying for a compile again
