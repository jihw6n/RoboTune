"""Interactive tuning session: the state behind the CLI `tune` command and the web UI."""

from __future__ import annotations

import math
import threading
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .predictor import FeatureFn, PredictorConfig
from .space import Config, ConfigSpace
from .tuner import METRIC_COLUMN, Goal, ModelGuided, Oracle

PRED_COLUMNS = ("e2e_p95", "e2e_p95_lo", "e2e_p95_hi", "mem_gb", "mem_gb_lo", "mem_gb_hi", "rmse", "rmse_lo", "rmse_hi")


def _clean(value: Any) -> Any:
    """JSON-safe scalars (NaN/inf -> None, numpy -> python)."""
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


class TuningSession:
    """recommend -> measure -> update, one trial at a time, with every prediction recorded *before*
    the measurement it refers to (so predicted-vs-measured plots are honest)."""

    def __init__(
        self,
        space: ConfigSpace,
        feature_fn: FeatureFn,
        stages: Sequence[str],
        oracle: Oracle,
        goal: Goal | None = None,
        prior: pd.DataFrame | None = None,
        n_init: int = 4,
        predictor_config: PredictorConfig | None = None,
        seed: int = 0,
    ):
        self.space, self.stages, self.oracle = space, tuple(stages), oracle
        self.feature_fn, self.prior, self.n_init, self.seed = feature_fn, prior, n_init, seed
        self.predictor_config = predictor_config or PredictorConfig()
        self.lock = threading.RLock()
        self.history: list[dict[str, Any]] = []
        self.goal = goal or Goal()
        self._new_strategy()

    def _new_strategy(self) -> None:
        self.strategy = ModelGuided(
            feature_fn=self.feature_fn, stages=self.stages, predictor_config=self.predictor_config, n_init=self.n_init, prior=self.prior
        )
        self.strategy.start(self.space, self.goal, self.seed)

    # ------------------------------------------------------------------ state
    def reset(self, goal: Goal | None = None, keep_history: bool = False) -> None:
        with self.lock:
            if goal is not None:
                self.goal = goal
            if not keep_history:
                self.history = []
                if hasattr(self.oracle, "reset"):
                    self.oracle.reset()
            self._new_strategy()
            for h in self.history:  # a changed goal changes which past trials count as feasible
                h["feasible"] = self.goal.feasible(h)

    @property
    def n_ok(self) -> int:
        return sum(h.get("status", "ok") == "ok" for h in self.history)

    def _measured(self) -> set[str]:
        return {h["key"] for h in self.history}

    def best(self) -> dict[str, Any] | None:
        feas = [h for h in self.history if h.get("feasible")]
        return min(feas, key=self.goal.objective_value) if feas else None

    def baseline(self) -> dict[str, Any] | None:
        key = self.space.key(self.space.default())
        return next((h for h in self.history if h["key"] == key and h.get("status", "ok") == "ok"), None)

    def closest(self) -> dict[str, Any] | None:
        ok = [h for h in self.history if h.get("status", "ok") == "ok"]
        return min(ok, key=self.goal.violation) if ok else None

    # ------------------------------------------------------------------ recommend
    def _phase(self) -> str:
        if not self.history:
            return "baseline"
        have_prior = self.prior is not None and len(self.prior) >= self.predictor_config.min_fit
        return "seed" if (self.n_ok < self.n_init and not have_prior) else "model"

    def _describe(self, config: Config) -> dict[str, Any]:
        default = self.space.default()
        return {"config": config, "key": self.space.key(config), "changed": [k for k in self.space.names if config[k] != default[k]]}

    def predict(self, configs: Sequence[Config]) -> list[dict[str, Any]] | None:
        """Predictions of the current model for arbitrary configs (None while there is no model)."""
        scored = self._score(configs)
        return scored[0] if scored else None

    def _score(self, configs: Sequence[Config]) -> tuple[list[dict[str, Any]], np.ndarray] | None:
        with self.lock:
            if self._phase() != "model" or self.strategy.fit(self.history) is None:
                return None
            pred, pf, acq = self.strategy.score(self.history, list(configs))
            out = []
            for i in range(len(configs)):
                item = {c: _clean(pred[c].iloc[i]) for c in PRED_COLUMNS}
                item.update({f"{s}_ms": _clean(pred[f"{s}_ms"].iloc[i]) for s in self.stages if f"{s}_ms" in pred})
                item["p_feasible"] = _clean(pf[i])
                out.append(item)
            return out, np.nan_to_num(acq, nan=-np.inf)

    def recommend(self, k: int = 5) -> dict[str, Any]:
        """The next configs worth measuring, best first."""
        with self.lock:
            phase = self._phase()
            measured = self._measured()
            if phase == "baseline":
                return {"phase": phase, "candidates": [self._describe(self.space.default())], "note": "먼저 기준(기본) 설정을 실측해 출발점을 확보합니다."}
            if phase == "seed":
                cfg = self.strategy._init_pick(self.history)
                return {
                    "phase": phase,
                    "candidates": [self._describe(cfg)],
                    "note": f"예측 모델을 학습하기 전 탐색용 설정입니다 ({self.n_ok}/{self.n_init}회 측정).",
                }
            cand = [c for c in self.space.configs() if self.space.key(c) not in measured]
            scored = self._score(cand) if cand else None
            if not scored:
                return {"phase": "seed", "candidates": [], "note": "측정 데이터가 부족합니다."}
            preds, acq = scored
            order = np.argsort(-acq, kind="stable")[:k]
            items = [{**self._describe(cand[i]), "pred": preds[i]} for i in order]
            model = self.strategy.predictor
            return {
                "phase": phase,
                "candidates": items,
                "model": {"n_train": model.n_train, "sigma": {m: _clean(s) for m, s in model.sigma.items()}},
                "max_p_feasible": _clean(max((p["p_feasible"] or 0.0) for p in preds)),
                "note": "",
            }

    # ------------------------------------------------------------------ measure
    def measure(self, config: Config, source: str = "manual") -> dict[str, Any]:
        """Measure one config with the oracle; the model's prior prediction is stored on the row."""
        with self.lock:
            config = self.space.validate(config)
            key = self.space.key(config)
            existing = next((h for h in self.history if h["key"] == key), None)
            if existing is not None:
                return existing
            pred = self.predict([config])
            row = dict(self.oracle.measure([config])[0])
            row.setdefault("key", key)
            for n in self.space.names:
                row.setdefault(n, config[n])
            row["feasible"] = self.goal.feasible(row)
            row["trial"] = len(self.history) + 1
            row["source"] = source
            row["pred"] = pred[0] if pred else None
            self.history.append(row)
            return row

    def step(self) -> dict[str, Any] | None:
        """One automatic trial: measure what the strategy proposes."""
        with self.lock:
            cfg = self.strategy.propose(self.history)
            if cfg is None:
                return None
            return self.measure(cfg, source="auto")

    def should_stop(self, patience: int = 6, min_gain: float = 0.01) -> str | None:
        """Why an automatic run may stop early, or None to continue."""
        best = self.best()
        if best is None:
            return None
        since = len(self.history) - best["trial"]
        if since >= patience:
            return f"최근 {patience}회 측정에서 더 나은 설정이 나오지 않았습니다."
        return None

    # ------------------------------------------------------------------ views
    def public_row(self, h: dict[str, Any]) -> dict[str, Any]:
        keep = ["trial", "key", "status", "feasible", "source", "error", "trial_cost_s", "e2e_p50", "e2e_p95", "mem_gb", "rmse", "staged_ms"]
        keep += [f"{s}_ms" for s in self.stages]
        row = {k: _clean(h.get(k)) for k in keep}
        row["config"] = {n: _clean(h[n]) for n in self.space.names}
        row["changed"] = [k for k in self.space.names if h[k] != self.space.default()[k]]
        row["pred"] = h.get("pred")
        row["violations"] = {
            metric: (h.get(METRIC_COLUMN[metric]) is not None and limit is not None and h[METRIC_COLUMN[metric]] > limit)
            for metric, limit in self.goal.limits().items()
        }
        return row

    def summary(self) -> dict[str, Any]:
        with self.lock:
            best, base, closest = self.best(), self.baseline(), self.closest()
            return {
                "goal": {**self.goal.limits(), "objective": self.goal.objective, "text": self.goal.describe()},
                "phase": self._phase(),
                "n_trials": len(self.history),
                "n_ok": self.n_ok,
                "n_feasible": sum(bool(h.get("feasible")) for h in self.history),
                "first_feasible_at": next((h["trial"] for h in self.history if h.get("feasible")), None),
                "cost_s": float(sum(h.get("trial_cost_s") or 0.0 for h in self.history)),
                "history": [self.public_row(h) for h in self.history],
                "best": self.public_row(best) if best else None,
                "baseline": self.public_row(base) if base else None,
                "closest": self.public_row(closest) if closest else None,
            }
