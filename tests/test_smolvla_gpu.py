"""Checks on the real model and GPU. Skipped unless a CUDA device is present and ROBOTUNE_GPU_TESTS=1
(they download/load SmolVLA and take a couple of minutes):

    ROBOTUNE_GPU_TESTS=1 pytest tests/test_smolvla_gpu.py -m gpu
"""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if not (os.environ.get("ROBOTUNE_GPU_TESTS") == "1" and _cuda()):
    pytest.skip("set ROBOTUNE_GPU_TESTS=1 on a CUDA machine to run", allow_module_level=True)


@pytest.fixture(scope="module")
def adapter():
    from robotune.adapters import make_adapter
    from robotune.env import load_env_file

    load_env_file()
    a = make_adapter("smolvla")
    a.load()
    return a


@pytest.fixture(scope="module")
def reference(adapter):
    from robotune.profiler import run_all_observations

    cfg = adapter.space().reference()
    adapter.setup(cfg)
    return run_all_observations(adapter, cfg)


def _rmse(adapter, reference, **over):
    from robotune.profiler import quality_metrics, run_all_observations

    cfg = adapter.space().validate({**adapter.space().reference(), **over})
    adapter.setup(cfg)
    return quality_metrics(run_all_observations(adapter, cfg), reference)


def test_default_config_is_bit_identical_to_lerobot(adapter):
    cfg = adapter.space().default()
    adapter.setup(cfg)
    for i in range(adapter.num_observations()):
        ours, theirs = adapter.infer(i, cfg), adapter.library_infer(i)
        assert float((ours - theirs).abs().max()) == 0.0


def test_reference_is_reproducible(adapter, reference):
    assert _rmse(adapter, reference)["rmse"] < 1e-6
    assert np.isfinite(reference).all() and reference.shape == (8, 50, 7)


@pytest.mark.parametrize("precision", ["fp32_tf32", "mixed", "mixed_tf32", "bf16", "fp16"])
def test_precisions_stay_close_to_the_reference(adapter, reference, precision):
    q = _rmse(adapter, reference, precision=precision)
    assert q["finite"] and q["rmse"] < 0.02


def test_lossless_knobs_do_not_move_the_output(adapter, reference):
    assert _rmse(adapter, reference, attn="sdpa")["rmse"] < 2e-3
    assert _rmse(adapter, reference, kv_cache="precomputed")["rmse"] < 2e-3


def test_lossy_knobs_are_visible_in_the_quality_metric(adapter, reference):
    few_steps = _rmse(adapter, reference, num_steps=2)["rmse"]
    assert 0.01 < few_steps < 0.2
    assert _rmse(adapter, reference, image_size=384)["rmse"] > 0.3  # the checkpoint is tuned for 512 px


def test_stage_profile_has_all_stages_and_memory(adapter, reference):
    from robotune.profiler import Protocol, measure

    cfg = adapter.space().default()
    adapter.setup(cfg)
    out = measure(adapter, cfg, Protocol(n_warmup=2, n_e2e=10, n_staged=4), reference)
    stages = out["latency_ms"]["stages"]
    assert set(stages) == {"vision", "prefill", "action"} and all(s["p50"] > 0 for s in stages.values())
    assert 0.5 < out["memory_gb"]["peak_alloc"] < 4.0
    assert out["stability"]["staged_consistent"]


def test_compiled_config_runs_and_is_faster(adapter, reference):
    from robotune.profiler import Protocol, measure

    proto = Protocol(n_warmup=2, n_e2e=10, n_staged=4)
    base = adapter.space().default()
    adapter.setup(base)
    slow = measure(adapter, base, proto, reference)["latency_ms"]["e2e"]["p50"]
    fast_cfg = {**base, "precision": "fp16", "attn": "sdpa", "kv_cache": "precomputed", "compile": "reduce-overhead"}
    adapter.setup(fast_cfg)
    out = measure(adapter, fast_cfg, proto, reference)
    assert out["quality"]["rmse"] < 0.02
    assert out["latency_ms"]["e2e"]["p50"] < slow / 2
