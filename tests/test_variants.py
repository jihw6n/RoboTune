"""Larger config spaces (staged, closed-loop) and what was added to search them. CPU only, no model."""

import math

import pytest

from robotune.adapters import feature_fn_for
from robotune.adapters.smolvla import SMOLVLA_LOOP_FEATURE_SETS, SMOLVLA_STAGED_FEATURE_SETS, smolvla_space
from robotune.closedloop import episode_set, pause_ticks, reaction_ms
from robotune.predictor import Featurizer
from robotune.tuner import Goal, ModelGuided, ReplayOracle, run_tuning


def test_variant_spaces_extend_the_basic_one():
    basic, staged, loop = smolvla_space(), smolvla_space("staged"), smolvla_space("loop")
    assert (len(basic), len(staged), len(loop)) == (1008, 69984, 5040)
    assert sum(len(k.values) - 1 for k in staged.knobs) == 25  # one-factor-at-a-time pass: 25 trials after the default
    assert loop.names[:-1] == basic.names and loop.knob("n_action_steps").default == 10
    assert {k.name: k.default for k in basic.knobs}.items() <= {**staged.default(), "compile": "none"}.items()
    with pytest.raises(ValueError):
        smolvla_space("nope")


@pytest.mark.parametrize("variant,sets", [("staged", SMOLVLA_STAGED_FEATURE_SETS), ("loop", SMOLVLA_LOOP_FEATURE_SETS)])
def test_variant_features_cover_their_feature_sets(variant, sets):
    space = smolvla_space(variant)
    fn = feature_fn_for("smolvla", {"space_variant": variant, "lang_tokens_true": 12.0})
    assert fn.sets is sets
    names = Featurizer(space, fn).names
    assert all(n in names for target in sets.values() for n in target)
    if variant == "staged":
        d = space.default()
        assert fn({**d, "lang_pad": "longest"})["prefix_len"] == fn(d)["prefix_len"] - 36.0
        assert fn({**d, "compile_action": "reduce-overhead"})["cudagraph_action"] == 1.0 and fn(d)["compiled_vision"] == 0.0


def test_real_time_helpers():
    assert [pause_ticks(ms) for ms in (17.0, 50.0, 50.1, 105.0, 151.0)] == [0, 0, 1, 2, 3]  # 20 Hz: one 50 ms period is free
    assert reaction_ms(10, 105.0) == pytest.approx(605.0) and reaction_ms(3, 18.0) == pytest.approx(168.0)
    eps = episode_set(10, 3)
    assert len(eps) == 30 and len(set(eps)) == 30


def test_large_space_is_searched_through_a_candidate_sample(space, feature_fn, table):
    # Same search as on the full table, but only a sample of the unmeasured configs is scored per trial.
    goal = Goal(latency_ms=25, quality_rmse=0.01)
    strategy = ModelGuided(feature_fn=feature_fn, stages=("vision", "prefill", "action"), max_candidates=64)
    res = run_tuning(space, ReplayOracle(table, space), strategy, goal, budget=40, seed=0, stop_at_first_feasible=True)
    assert res.first_feasible_at is not None
    left = [i for i, k in enumerate(strategy.keys) if k not in {h["key"] for h in res.history}]
    picked = strategy._sample_candidates(res.history, left)
    assert 64 <= len(picked) < len(left)
    # every unmeasured step count of a setup that was already built stays in the candidate set
    built = {space.load_key(h) for h in res.history}
    same_setup = [i for i in left if space.load_key(strategy.all[i]) in built]
    assert same_setup and set(same_setup) <= set(picked)
    assert not math.isnan(res.cost_s())
