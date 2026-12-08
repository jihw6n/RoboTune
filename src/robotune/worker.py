"""Measurement worker process.

Runs in its own process so a failing config (compile error, CUDA error, OOM) cannot take the tuner
down, and so memory/compile state of one trial cannot leak into another process's numbers.

Protocol: one JSON object per line. Commands arrive on stdin, events leave on the *original*
stdout; everything libraries print is redirected to stderr (the runner sends that to a log file).

    -> {"op": "group", "configs": [...], "protocol": {...}, "warm_only": false}
    <- {"event": "setup", ...}  {"event": "result", "record": {...}} ...  {"event": "done"}
    -> {"op": "stock", "n": 20}
    <- {"event": "result", "record": {... "kind": "stock"}}  {"event": "done"}
    -> {"op": "exit"}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np


def _reference_path(work: Path, adapter, space) -> Path:
    desc = adapter.describe()
    ident = json.dumps([desc.get("adapter"), desc.get("model_id"), getattr(adapter, "fixture", ""), space.key(space.reference())])
    return work / "reference" / f"{desc.get('adapter')}-{hashlib.sha1(ident.encode()).hexdigest()[:12]}.npy"


def load_or_compute_reference(adapter, work: Path) -> np.ndarray:
    """Outputs of the reference config on every evaluation observation (computed once, then cached)."""
    from .profiler import run_all_observations

    space = adapter.space()
    path = _reference_path(work, adapter, space)
    if path.is_file():
        return np.load(path)
    ref_cfg = space.reference()
    adapter.setup(ref_cfg)
    ref = run_all_observations(adapter, ref_cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, ref)
    os.replace(tmp, path)  # atomic: parallel workers may race, the values are identical
    return ref


def _fail(space, cfg, exc: BaseException, cost: dict) -> dict[str, Any]:
    return {
        "kind": "config",
        "key": space.key(cfg),
        "config": cfg,
        "status": "failed",
        "error": f"{type(exc).__name__}: {str(exc)[:600]}",
        "trace": traceback.format_exc()[-1500:],
        "cost_s": cost,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RoboTune measurement worker (JSON lines on stdin/stdout)")
    ap.add_argument("--adapter", default="smolvla")
    ap.add_argument("--adapter-kwargs", default="{}")
    args = ap.parse_args(argv)

    channel = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # library prints must not corrupt the protocol channel
    sys.stdout = sys.stderr

    def emit(obj: dict[str, Any]) -> None:
        channel.write(json.dumps(obj, ensure_ascii=False, default=_default) + "\n")
        channel.flush()

    from .adapters import make_adapter
    from .env import gpu_other_usage_mb, gpu_process_mb, hardware_info, load_env_file, software_info, work_dir
    from .profiler import Protocol, measure, quality_metrics, summarize

    load_env_file()
    t_start = time.perf_counter()
    try:
        adapter = make_adapter(args.adapter, **json.loads(args.adapter_kwargs))
        adapter.load()
        space = adapter.space()
        work = work_dir()
        reference = load_or_compute_reference(adapter, work)
    except BaseException as exc:  # noqa: BLE001 - report and die
        emit({"event": "fatal", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]})
        return 1
    emit(
        {
            "event": "ready",
            "pid": os.getpid(),
            "load_s": time.perf_counter() - t_start,
            "describe": adapter.describe(),
            "hardware": hardware_info(),
            "software": software_info(),
            "stages": list(adapter.stages),
            "reference": space.reference(),
        }
    )

    current_load_key: str | None = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        op = cmd.get("op")
        if op == "exit":
            break
        try:
            if op == "group":
                configs = [space.validate(c) for c in cmd["configs"]]
                if len(space.group_by_load(configs)) != 1:
                    raise ValueError("a group must share all load-level knobs")
                protocol = Protocol(**cmd.get("protocol", {}))
                load_key = space.load_key(configs[0])
                t0 = time.perf_counter()
                try:
                    if load_key != current_load_key:  # consecutive trials of one setup (e.g. other step counts) reuse it
                        current_load_key = None
                        adapter.setup(configs[0])
                        current_load_key = load_key
                except Exception as exc:  # noqa: BLE001
                    cost = {"setup": time.perf_counter() - t0}
                    for cfg in configs:
                        emit({"event": "result", "record": _fail(space, cfg, exc, cost)})
                    emit({"event": "done"})
                    continue
                setup_s = time.perf_counter() - t0
                emit({"event": "setup", "load_key": space.load_key(configs[0]), "setup_s": setup_s})
                for cfg in configs:
                    cost: dict[str, float] = {"setup": setup_s}
                    try:
                        if cmd.get("warm_only"):
                            t0 = time.perf_counter()
                            adapter.infer(0, cfg)
                            adapter.synchronize()
                            emit(
                                {
                                    "event": "result",
                                    "record": {
                                        "kind": "warm",
                                        "key": space.key(cfg),
                                        "load_key": space.load_key(cfg),
                                        "config": cfg,
                                        "status": "ok",
                                        "cost_s": {**cost, "first_call": time.perf_counter() - t0},
                                    },
                                }
                            )
                            continue
                        other_before = gpu_other_usage_mb()
                        result = measure(adapter, cfg, protocol, reference)
                        actions = result.pop("_actions")
                        if hasattr(adapter, "gt_metrics"):
                            result["quality"].update(adapter.gt_metrics(actions))
                        if cmd.get("actions_dir"):
                            out = Path(cmd["actions_dir"])
                            out.mkdir(parents=True, exist_ok=True)
                            np.save(out / (hashlib.sha1(space.key(cfg).encode()).hexdigest()[:16] + ".npy"), actions.astype(np.float32))
                        proc_mb = gpu_process_mb()
                        if proc_mb is not None:
                            result["memory_gb"]["process_nvml"] = proc_mb / 1e3
                        result["cost_s"] = {**cost, **result["cost_s"]}
                        emit(
                            {
                                "event": "result",
                                "record": {
                                    "kind": "config",
                                    "key": space.key(cfg),
                                    "config": cfg,
                                    "status": "ok",
                                    "protocol": protocol.to_dict(),
                                    "env": {"other_gpu_mb": other_before, "pid": os.getpid()},
                                    **result,
                                },
                            }
                        )
                    except Exception as exc:  # noqa: BLE001 - a failed config is a valid outcome
                        emit({"event": "result", "record": _fail(space, cfg, exc, cost)})
                        if "CUDA error" in str(exc) or "out of memory" in str(exc).lower():
                            emit({"event": "fatal", "error": "device left in an undefined state; restart the worker"})
                            return 2
                emit({"event": "done"})
            elif op == "stock":
                # Latency of the unmodified library call, for an honest "out of the box" baseline.
                if not hasattr(adapter, "library_infer"):
                    raise ValueError("adapter has no stock library path")
                adapter.setup(space.default())
                current_load_key = space.load_key(space.default())
                n_obs = adapter.num_observations()
                outs = []
                for i in range(3):
                    adapter.library_infer(i % n_obs)
                samples = []
                for i in range(int(cmd.get("n", 20))):
                    adapter.synchronize()
                    t0 = time.perf_counter()
                    out = adapter.library_infer(i % n_obs)
                    adapter.synchronize()
                    samples.append((time.perf_counter() - t0) * 1e3)
                    if i < n_obs:
                        outs.append(out.detach().float().cpu().numpy())
                import torch

                emit(
                    {
                        "event": "result",
                        "record": {
                            "kind": "stock",
                            "key": "stock",
                            "status": "ok",
                            "latency_ms": {"e2e": summarize(samples)},
                            "memory_gb": {"peak_alloc": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None},
                            "quality": quality_metrics(np.stack(outs), reference[: len(outs)]),
                            "note": "library sample_actions with as-loaded weights (same numerics as the default config)",
                        },
                    }
                )
                emit({"event": "done"})
            else:
                raise ValueError(f"unknown op {op!r}")
        except Exception as exc:  # noqa: BLE001
            emit({"event": "error", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]})
            emit({"event": "done"})
    adapter.close()
    return 0


def _default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


if __name__ == "__main__":
    raise SystemExit(main())
