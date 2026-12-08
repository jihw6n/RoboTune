"""Stage-wise latency / memory / output-quality measurement of one execution config."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .adapters.base import StageClock, VLAAdapter
from .space import Config


@dataclass(frozen=True)
class Protocol:
    """How one config is measured. Kept in every record so results stay comparable."""

    n_warmup: int = 3  # untimed calls after the first (compile-triggering) call ...
    warmup_s: float = 0.5  # ... and keep warming until this much time has passed (GPU clocks ramp up)
    n_e2e: int = 30  # end-to-end calls (single device sync at the end) -> the latency the constraint uses
    n_staged: int = 10  # calls with a device sync after every stage -> stage breakdown
    stability_tol: float = 0.03  # two consecutive e2e half-blocks must agree on their median within this
    max_blocks: int = 6  # give up waiting for a steady state after this many half-blocks
    tail_recheck: float = 1.12  # if p95 exceeds this multiple of the median, double the sample before trusting it

    def to_dict(self) -> dict:
        return asdict(self)


class _Clock(StageClock):
    """Wall-clock stage timer. In staged mode it syncs the device at every stage boundary."""

    def __init__(self, adapter: VLAAdapter, staged: bool, torch_mod=None):
        self.adapter, self.staged, self.torch = adapter, staged, torch_mod
        self.stage_ms: dict[str, float] = {}
        self.stage_peak: dict[str, int] = {}

    def start(self) -> None:
        self.adapter.synchronize()
        if self.staged and self.torch is not None:
            self.torch.cuda.reset_peak_memory_stats()
        self.t0 = self.t_last = time.perf_counter()

    def mark(self, stage: str) -> None:
        if not self.staged:
            return
        self.adapter.synchronize()
        now = time.perf_counter()
        self.stage_ms[stage] = (now - self.t_last) * 1e3
        if self.torch is not None:
            self.stage_peak[stage] = self.torch.cuda.max_memory_allocated()
            self.torch.cuda.reset_peak_memory_stats()
        self.t_last = time.perf_counter()

    def total_ms(self) -> float:
        self.adapter.synchronize()
        return (time.perf_counter() - self.t0) * 1e3


def summarize(samples_ms: list[float]) -> dict[str, float]:
    a = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
        "std": float(a.std()),
    }


def quality_metrics(actions: np.ndarray, reference: np.ndarray, exec_horizon: int = 10) -> dict[str, Any]:
    """Deviation of an action-chunk batch [K, chunk, dim] from the reference config's output.

    Units are the policy's normalised action space (each dimension has unit variance over the
    training data), so 0.05 means "5 % of one standard deviation of that action dimension".
    """
    diff = actions.astype(np.float64) - reference.astype(np.float64)
    if not np.isfinite(diff).all():
        return {"finite": False, "rmse": float("inf"), "rmse_exec": float("inf"), "max_abs": float("inf"), "rmse_per_obs": []}
    per_obs = np.sqrt((diff**2).mean(axis=(1, 2)))
    return {
        "finite": True,
        "rmse": float(np.sqrt((diff**2).mean())),
        "rmse_exec": float(np.sqrt((diff[:, :exec_horizon] ** 2).mean())),
        "max_abs": float(np.abs(diff).max()),
        "rmse_per_obs": [float(x) for x in per_obs],
    }


def run_all_observations(adapter: VLAAdapter, config: Config) -> np.ndarray:
    """Action chunks of every evaluation observation, [K, chunk, dim] float32."""
    outs = [adapter.infer(i, config).detach().float().cpu().numpy() for i in range(adapter.num_observations())]
    return np.stack(outs)


def measure(adapter: VLAAdapter, config: Config, protocol: Protocol, reference: np.ndarray | None) -> dict[str, Any]:
    """Measure one config whose load-level knobs are already applied via adapter.setup()."""
    try:
        import torch

        cuda = torch.cuda.is_available() and getattr(adapter, "device", "cpu").startswith("cuda")
    except ImportError:  # pragma: no cover - torch is a hard dependency of real adapters
        torch, cuda = None, False
    tmod = torch if cuda else None
    n_obs = adapter.num_observations()
    t_begin = time.perf_counter()

    # First call: pays compilation / graph capture / lazy initialisation.
    t0 = time.perf_counter()
    adapter.infer(0, config)
    adapter.synchronize()
    first_call_s = time.perf_counter() - t0
    i = 0
    while i < protocol.n_warmup or time.perf_counter() - t0 - first_call_s < protocol.warmup_s:
        adapter.infer((i + 1) % n_obs, config)
        i += 1
    adapter.synchronize()
    warmup_s = time.perf_counter() - t_begin

    # End-to-end latency (single sync). Measured in half-blocks until two consecutive ones agree, so a
    # transient (clock ramp-up, a neighbour's burst) cannot pass as a property of the config.
    def e2e_block(n: int) -> list[float]:
        out = []
        for j in range(n):
            clock = _Clock(adapter, staged=False)
            adapter.infer(j % n_obs, config, clock)
            out.append(clock.total_ms())
        return out

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    half = max(protocol.n_e2e // 2, 2)
    blocks = [e2e_block(half)]
    stable = False
    while len(blocks) < protocol.max_blocks:
        blocks.append(e2e_block(half))
        a, b = float(np.median(blocks[-2])), float(np.median(blocks[-1]))
        if abs(a - b) <= protocol.stability_tol * min(a, b):
            stable = True
            break
    e2e = blocks[-2] + blocks[-1]
    # A short burst of slow calls can inflate p95 of a small sample. Doubling the sample keeps a real
    # tail (>= 5 % slow calls) and washes out a one-off burst.
    tail_extended = False
    if protocol.tail_recheck and float(np.percentile(e2e, 95)) > protocol.tail_recheck * float(np.median(e2e)):
        e2e = e2e + e2e_block(half) + e2e_block(half)
        tail_extended = True
    memory: dict[str, Any] = {}
    if cuda:
        memory = {"peak_alloc": torch.cuda.max_memory_allocated() / 1e9, "peak_reserved": torch.cuda.max_memory_reserved() / 1e9}

    # Stage breakdown (sync after each stage); repeated once if it disagrees with the e2e latency.
    def staged_block() -> tuple[dict[str, list[float]], dict[str, int]]:
        samples: dict[str, list[float]] = {s: [] for s in adapter.stages}
        peaks: dict[str, int] = {s: 0 for s in adapter.stages}
        for j in range(protocol.n_staged):
            clock = _Clock(adapter, staged=True, torch_mod=tmod)
            adapter.infer(j % n_obs, config, clock)
            for s in adapter.stages:
                samples[s].append(clock.stage_ms[s])
                peaks[s] = max(peaks[s], clock.stage_peak.get(s, 0))
        return samples, peaks

    e2e_p50 = float(np.median(e2e))
    for _attempt in range(2):
        stage_samples, stage_peaks = staged_block()
        staged_p50 = float(np.median([sum(stage_samples[s][j] for s in adapter.stages) for j in range(protocol.n_staged)]))
        staged_consistent = abs(staged_p50 - e2e_p50) <= 0.12 * e2e_p50
        if staged_consistent:
            break
    if cuda:
        memory["per_stage_peak_alloc"] = {s: v / 1e9 for s, v in stage_peaks.items()}
    if hasattr(adapter, "weights_bytes"):
        memory["weights"] = adapter.weights_bytes() / 1e9
    measure_s = time.perf_counter() - t_begin - warmup_s

    # Output quality against the reference config on identical inputs and identical initial noise.
    t0 = time.perf_counter()
    actions = run_all_observations(adapter, config)
    quality = quality_metrics(actions, reference) if reference is not None else None
    quality_s = time.perf_counter() - t0

    stages = {s: summarize(v) for s, v in stage_samples.items()}
    staged_total = [sum(stage_samples[s][i] for s in adapter.stages) for i in range(protocol.n_staged)]
    return {
        "latency_ms": {"stages": stages, "staged_total": summarize(staged_total), "e2e": summarize(e2e)},
        "stability": {
            "stable": stable,
            "e2e_blocks": len(blocks),
            "e2e_block_p50": [float(np.median(b)) for b in blocks],
            "tail_extended": tail_extended,
            "staged_consistent": staged_consistent,
        },
        "memory_gb": memory,
        "quality": quality,
        "cost_s": {"first_call": first_call_s, "warmup": warmup_s, "measure": measure_s, "quality": quality_s},
        "_actions": actions,
    }
