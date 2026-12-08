"""Model adapters. Heavy dependencies (torch, lerobot) are imported lazily inside each adapter."""

from __future__ import annotations

from .base import STAGE_LABELS, STAGES, NullClock, StageClock, VLAAdapter


def make_adapter(name: str, **kwargs) -> VLAAdapter:
    if name == "smolvla":
        from .smolvla import SmolVLAAdapter

        return SmolVLAAdapter(**kwargs)
    if name == "toy":
        from .toy import ToyVLAAdapter

        return ToyVLAAdapter(**kwargs)
    raise KeyError(f"unknown adapter {name!r} (available: smolvla, toy)")


def feature_fn_for(name: str, model_desc: dict | None = None):
    """Config -> feature dict for a stored target, without loading the model (replay, planning)."""
    if name == "smolvla":
        from . import smolvla as m

        desc = {**m.STATIC_DESC, **(model_desc or {})}
        features, sets = {
            "staged": (m.smolvla_staged_features, m.SMOLVLA_STAGED_FEATURE_SETS),
            "loop": (m.smolvla_loop_features, m.SMOLVLA_LOOP_FEATURE_SETS),
        }.get(desc.get("space_variant"), (m.smolvla_features, m.SMOLVLA_FEATURE_SETS))

        def fn(config):
            return features(config, desc)

        fn.sets = sets  # per-target feature subsets, read by the predictor
        return fn
    return make_adapter(name).features


__all__ = ["STAGES", "STAGE_LABELS", "NullClock", "StageClock", "VLAAdapter", "feature_fn_for", "make_adapter"]
