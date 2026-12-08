"""End-to-end on CPU with the toy adapter: worker process -> profiler -> store -> live tuning loop."""

import numpy as np
import pytest

from robotune.adapters import make_adapter
from robotune.profiler import Protocol, measure, quality_metrics, run_all_observations
from robotune.runner import Runner
from robotune.store import MeasurementStore, flatten
from robotune.tuner import Goal, LiveOracle, ModelGuided, run_tuning

FAST = Protocol(n_warmup=1, warmup_s=0.0, n_e2e=6, n_staged=3, max_blocks=3)


def test_profiler_measures_every_stage_in_process():
    adapter = make_adapter("toy")
    adapter.load()
    space = adapter.space()
    ref_cfg = space.reference()
    adapter.setup(ref_cfg)
    reference = run_all_observations(adapter, ref_cfg)
    assert reference.shape == (4, 10, 8)

    out = measure(adapter, ref_cfg, FAST, reference)
    assert set(out["latency_ms"]["stages"]) == {"vision", "prefill", "action"}
    assert all(s["p50"] > 0 for s in out["latency_ms"]["stages"].values())
    assert out["latency_ms"]["e2e"]["p95"] >= out["latency_ms"]["e2e"]["p50"] > 0
    assert out["quality"]["rmse"] == 0.0  # the reference config reproduces itself exactly

    lossy = {**ref_cfg, "num_steps": 2}
    q = quality_metrics(run_all_observations(adapter, lossy), reference)
    assert q["finite"] and q["rmse"] > 1e-4
    with pytest.raises(RuntimeError):
        adapter.infer(0, {**ref_cfg, "precision": "fp32"})  # load-level knob changed without setup()


def test_quality_metrics_flags_non_finite_outputs():
    ref = np.zeros((2, 5, 3), dtype=np.float32)
    bad = ref.copy()
    bad[0, 0, 0] = np.nan
    q = quality_metrics(bad, ref)
    assert not q["finite"] and q["rmse"] == float("inf")


def test_worker_runner_store_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOTUNE_WORK_DIR", str(tmp_path / "work"))
    store = MeasurementStore(tmp_path / "data")
    with Runner("toy", store=store, protocol=FAST, session="t") as runner:
        space = runner.space
        base = space.default()
        recs = runner.measure([base, {**base, "num_steps": 2}, {**base, "precision": "fp32", "image_size": 32}])
        assert [r["status"] for r in recs] == ["ok", "ok", "ok"]
        assert recs[0]["quality"]["rmse"] == 0.0 and recs[1]["quality"]["rmse"] > 0
        assert recs[0]["cost_s"]["setup"] >= 0 and recs[0]["protocol"]["n_e2e"] == 6
        with pytest.raises(ValueError):
            runner.measure([{**base, "precision": "int8"}])
    assert store.meta()["adapter"] == "toy" and store.meta()["stages"] == ["vision", "prefill", "action"]
    df = store.frame(space)
    assert len(df) == 3 and {"vision_ms", "prefill_ms", "action_ms", "e2e_p95", "rmse", "stable"} <= set(df.columns)
    assert flatten(recs[2])["image_size"] == 32


def test_live_tuning_loop_on_the_toy_model(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOTUNE_WORK_DIR", str(tmp_path / "work"))
    adapter = make_adapter("toy")
    with Runner("toy", protocol=FAST, session="t") as runner:
        goal = Goal(quality_rmse=1e-6)  # only exact-output configs qualify; minimise latency among them
        strategy = ModelGuided(feature_fn=adapter.features, stages=adapter.stages, n_init=3)
        res = run_tuning(runner.space, LiveOracle(runner), strategy, goal, budget=8, seed=0)
    assert res.trials == 8 and len({h["key"] for h in res.history}) == 8
    assert res.first_feasible_at == 1  # the default config is the reference here
    assert all(h["trial_cost_s"] > 0 for h in res.history)
    assert res.best is not None and res.best["rmse"] <= 1e-6
