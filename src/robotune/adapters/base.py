"""Adapter interface: how RoboTune drives one VLA model family stage by stage."""

from __future__ import annotations

import abc
from typing import Any

from ..space import Config, ConfigSpace

#: Canonical VLA inference stages. A model implements the subset it has.
STAGES = ("vision", "prefill", "decode", "action")

STAGE_LABELS = {
    "vision": "Vision Encoder",
    "prefill": "LLM Prefill",
    "decode": "LLM Decode",
    "action": "Action Expert",
}


class StageClock(abc.ABC):
    """Receives stage boundaries from an adapter while it runs one inference."""

    @abc.abstractmethod
    def start(self) -> None: ...

    @abc.abstractmethod
    def mark(self, stage: str) -> None:
        """Called right after `stage` finished."""


class NullClock(StageClock):
    def start(self) -> None:
        pass

    def mark(self, stage: str) -> None:
        pass


class VLAAdapter(abc.ABC):
    """One model family on one device.

    Lifecycle: load() once per process -> setup(config) for every load-level change ->
    infer(...) as often as needed.
    """

    #: registry name of the adapter
    name: str = ""
    #: stages this model has, in execution order
    stages: tuple[str, ...] = ()

    @abc.abstractmethod
    def load(self) -> None:
        """Load weights and evaluation inputs."""

    @abc.abstractmethod
    def space(self) -> ConfigSpace:
        """Execution-config space for this model."""

    @abc.abstractmethod
    def describe(self) -> dict[str, Any]:
        """Static model/workload descriptor (sizes, layer counts, token counts)."""

    @abc.abstractmethod
    def features(self, config: Config) -> dict[str, float]:
        """Numeric features of a config for the performance predictor (no measurement needed)."""

    @abc.abstractmethod
    def setup(self, config: Config) -> None:
        """Apply the load-level knobs of `config` (precision, attention, compilation, ...)."""

    @abc.abstractmethod
    def num_observations(self) -> int: ...

    @abc.abstractmethod
    def infer(self, obs_index: int, config: Config, clock: StageClock | None = None):
        """Run one inference on evaluation observation `obs_index`; return the action chunk
        as a float32 CPU-convertible tensor of shape [chunk, action_dim] in normalised units."""

    def synchronize(self) -> None:
        """Block until queued device work is done (CUDA: torch.cuda.synchronize)."""

    def close(self) -> None:
        pass
