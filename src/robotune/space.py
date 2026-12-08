"""Execution-config space: the knobs RoboTune may change without touching model weights or structure."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

Config = dict[str, Any]


@dataclass(frozen=True)
class Knob:
    """One execution setting.

    level:
        "load" -- changing it needs a model re-setup (dtype cast, recompile, ...), so every distinct
                  combination of load-level knobs is a separate, costly trial setup.
        "run"  -- free to change between two inference calls.
    default:   what the model does out of the box (the baseline an engineer starts from).
    reference: the value used to produce reference outputs for the quality metric.
    setup_cost_s: rough seconds a value adds when a setup using it is opened for the first time
                  (e.g. compilation). A hint from the adapter author; the tuner replaces it with
                  what it observes.
    """

    name: str
    values: tuple
    default: Any
    reference: Any
    level: str = "load"
    label: str = ""
    help: str = ""
    value_labels: dict = field(default_factory=dict, compare=False, hash=False)
    setup_cost_s: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if self.level not in ("load", "run"):
            raise ValueError(f"{self.name}: level must be 'load' or 'run'")
        for v in (self.default, self.reference):
            if v not in self.values:
                raise ValueError(f"{self.name}: {v!r} is not one of {self.values}")


class ConfigSpace:
    """A finite grid of configs (the cartesian product of knob values)."""

    def __init__(self, knobs: Iterable[Knob]):
        self.knobs: tuple[Knob, ...] = tuple(knobs)
        self._by_name = {k.name: k for k in self.knobs}
        if len(self._by_name) != len(self.knobs):
            raise ValueError("duplicate knob names")

    # ---- basics
    @property
    def names(self) -> tuple[str, ...]:
        return tuple(k.name for k in self.knobs)

    def knob(self, name: str) -> Knob:
        return self._by_name[name]

    def setup_cost_hint(self, config: Config) -> float:
        """Rough seconds to open this config's setup for the first time, from the knobs' hints."""
        return float(sum(k.setup_cost_s.get(config[k.name], 0.0) for k in self.knobs if k.level == "load"))

    def __len__(self) -> int:
        n = 1
        for k in self.knobs:
            n *= len(k.values)
        return n

    def __iter__(self) -> Iterator[Config]:
        for combo in itertools.product(*(k.values for k in self.knobs)):
            yield dict(zip(self.names, combo))

    def configs(self) -> list[Config]:
        return list(self)

    def default(self) -> Config:
        return {k.name: k.default for k in self.knobs}

    def reference(self) -> Config:
        return {k.name: k.reference for k in self.knobs}

    def validate(self, config: Config) -> Config:
        """Return a normalised copy (knob order, declared value types) or raise ValueError."""
        unknown = set(config) - set(self._by_name)
        if unknown:
            raise ValueError(f"unknown knobs: {sorted(unknown)}")
        out: Config = {}
        for k in self.knobs:
            if k.name not in config:
                raise ValueError(f"missing knob: {k.name}")
            value = config[k.name]
            match = next((v for v in k.values if v == value or str(v) == str(value)), None)
            if match is None:
                raise ValueError(f"{k.name}={value!r} is not one of {k.values}")
            out[k.name] = match
        return out

    # ---- keys
    def key(self, config: Config) -> str:
        return "|".join(f"{k.name}={config[k.name]}" for k in self.knobs)

    def parse_key(self, key: str) -> Config:
        raw = dict(part.split("=", 1) for part in key.split("|"))
        return self.validate(raw)

    def load_knobs(self) -> tuple[Knob, ...]:
        return tuple(k for k in self.knobs if k.level == "load")

    def run_knobs(self) -> tuple[Knob, ...]:
        return tuple(k for k in self.knobs if k.level == "run")

    def load_key(self, config: Config) -> str:
        return "|".join(f"{k.name}={config[k.name]}" for k in self.load_knobs())

    def group_by_load(self, configs: Iterable[Config]) -> dict[str, list[Config]]:
        """Group configs that share every load-level knob (one setup serves the whole group)."""
        groups: dict[str, list[Config]] = {}
        for c in configs:
            groups.setdefault(self.load_key(c), []).append(c)
        return groups

    def neighbours(self, config: Config) -> list[Config]:
        """All configs that differ from `config` in exactly one knob."""
        out = []
        for k in self.knobs:
            for v in k.values:
                if v != config[k.name]:
                    out.append({**config, k.name: v})
        return out

    def describe(self) -> list[dict]:
        return [
            {
                "name": k.name,
                "values": list(k.values),
                "default": k.default,
                "reference": k.reference,
                "level": k.level,
                "label": k.label or k.name,
                "help": k.help,
                "value_labels": {str(v): k.value_labels.get(v, str(v)) for v in k.values},
            }
            for k in self.knobs
        ]
