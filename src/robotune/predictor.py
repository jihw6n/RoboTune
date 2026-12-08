"""AI performance predictor: execution config -> stage latencies, peak memory, output deviation.

Gradient-boosted regression trees are trained on the measurements collected so far. Two things make
the model usable with only a handful of measured configs:

* **Stage structure.** Latency is not predicted as one number. Each VLA stage gets its own model
  (vision, prefill, action *per denoising step*) and the end-to-end latency is recomposed as
  ``(vision + prefill + steps x action_step) x tail`` -- so e.g. the effect of the step count is
  known by construction instead of having to be learned from samples.
* **Uncertainty.** A small bootstrap ensemble gives a spread per prediction; together with the
  cross-validated residual it yields ``P(metric <= limit)``, which the recommender ranks by.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from .space import Config, ConfigSpace

FeatureFn = Callable[[Config], dict[str, float]]
QUALITY_FLOOR = 1e-4  # rmse below this is numerically "identical"; keeps the log target bounded


@dataclass(frozen=True)
class PredictorConfig:
    structured: bool = True  # stage-wise latency model (False: one monolithic latency model)
    stage_features: bool = True  # each target only sees the features its adapter declares relevant
    base: str = "auto"  # "auto": log-linear main effects below `switch_n` samples, boosted trees from there on;
    #                      "ridge": main effects + trees on the residual; "none": trees only
    trees: bool = True  # False: main-effects model only (ablation)
    switch_n: int = 6  # sample count at which "auto" hands over from the linear model to the trees
    disagreement: bool = True  # widen uncertainty where an additive model disagrees with the trees
    n_stumps: int = 150  # size of that additive (depth-1) companion model
    n_members: int = 6  # bootstrap ensemble size
    n_estimators: int = 120
    learning_rate: float = 0.08
    max_depth: int = 3
    subsample: float = 0.85
    ridge_alpha: float = 0.3
    min_fit: int = 3  # below this many samples every target falls back to its mean
    unseen_sigma: float = 0.6  # extra log-space uncertainty per knob value the training data never contained
    default_sigma: float = 0.35  # log-space residual assumed until cross-validation is possible
    seed: int = 0


class Featurizer:
    """Config -> numeric vector: structural features from the adapter plus one-hot knob values."""

    def __init__(self, space: ConfigSpace, feature_fn: FeatureFn):
        self.space, self.feature_fn = space, feature_fn
        probe = feature_fn(space.default())
        self.struct_names = list(probe)
        self.onehot = [(k.name, v) for k in space.knobs if not _is_numeric(k.values) for v in k.values]
        self.names = self.struct_names + [f"{k}={v}" for k, v in self.onehot]

    def transform(self, configs: Sequence[Config]) -> np.ndarray:
        rows = []
        for c in configs:
            f = self.feature_fn(c)
            rows.append([f[n] for n in self.struct_names] + [float(c[k] == v) for k, v in self.onehot])
        return np.asarray(rows, dtype=np.float64).reshape(len(configs), len(self.names))


def _is_numeric(values: Iterable[Any]) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)


class _Regressor:
    """Ridge main effects + boosted trees on the residual (or trees alone). Works from n = 1."""

    def __init__(self, cfg: PredictorConfig, seed: int, additive: bool = False):
        self.cfg, self.seed, self.additive = cfg, seed, additive
        self.mean, self.ridge, self.gbm = 0.0, None, None
        self.mu, self.sd = None, None

    def fit(self, x: np.ndarray, y: np.ndarray, sample_idx: np.ndarray | None = None) -> "_Regressor":
        if sample_idx is not None:
            x, y = x[sample_idx], y[sample_idx]
        ok = np.isfinite(y)  # a metric the device cannot report (e.g. GPU memory on CPU) stays unknown
        x, y = x[ok], y[ok]
        n = len(y)
        if n == 0:
            self.mean = float("nan")
            return self
        self.mean = float(y.mean())
        if n < self.cfg.min_fit or float(np.ptp(y)) < 1e-12:
            return self
        resid = y - self.mean
        base = self.cfg.base
        if base == "auto":
            base = "ridge-only" if (n < self.cfg.switch_n or not self.cfg.trees) else "none"
        if base in ("ridge", "ridge-only"):
            self.mu, self.sd = x.mean(0), x.std(0)
            self.sd[self.sd < 1e-9] = 1.0
            self.ridge = Ridge(alpha=self.cfg.ridge_alpha).fit((x - self.mu) / self.sd, resid)
            resid = resid - self.ridge.predict((x - self.mu) / self.sd)
        if self.cfg.trees and base != "ridge-only" and n >= max(self.cfg.min_fit, 6) and float(np.ptp(resid)) > 1e-9:
            if self.additive:  # depth-1 trees: a sum of per-feature effects, no interactions
                self.gbm = GradientBoostingRegressor(
                    n_estimators=self.cfg.n_stumps, learning_rate=0.1, max_depth=1, random_state=self.seed
                ).fit(x, resid)
            else:
                self.gbm = GradientBoostingRegressor(
                    n_estimators=self.cfg.n_estimators,
                    learning_rate=self.cfg.learning_rate,
                    max_depth=self.cfg.max_depth,
                    subsample=self.cfg.subsample if n >= 8 else 1.0,
                    min_samples_leaf=1 if n < 40 else 2,
                    random_state=self.seed,
                ).fit(x, resid)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = np.full(len(x), self.mean)
        if self.ridge is not None:
            out = out + self.ridge.predict((x - self.mu) / self.sd)
        if self.gbm is not None:
            out = out + self.gbm.predict(x)
        return out


class Predictor:
    """Fit on a measurement table, predict any config of the space.

    Expected columns of the training frame: the knobs, ``<stage>_ms`` for every stage, ``e2e_p95``,
    ``mem_gb`` and ``rmse`` (rows with missing values in a column are skipped for that target).
    """

    #: metrics the recommender may constrain -> column in the measurement table
    METRICS = {"latency": "e2e_p95", "memory": "mem_gb", "quality": "rmse"}

    def __init__(self, space: ConfigSpace, feature_fn: FeatureFn, stages: Sequence[str], config: PredictorConfig | None = None, step_knob: str | None = "num_steps", step_stage: str = "action"):
        self.space, self.stages = space, tuple(stages)
        self.cfg = config or PredictorConfig()
        self.feat = Featurizer(space, feature_fn)
        # Optional domain knowledge from the adapter: target -> names of the features that can affect it.
        sets = getattr(feature_fn, "sets", None) if self.cfg.stage_features else None
        self.columns: dict[str, np.ndarray] = {}
        for target, names in (sets or {}).items():
            missing = [n for n in names if n not in self.feat.names]
            if missing:
                raise KeyError(f"feature set of {target!r} names unknown features: {missing}")
            self.columns[target] = np.array([self.feat.names.index(n) for n in names])
        self.step_knob = step_knob if step_knob in space.names else None
        self.step_stage = step_stage
        self.members: list[dict[str, _Regressor]] = []
        self.companion: dict[str, _Regressor] | None = None
        self.sigma: dict[str, float] = {}
        self.n_train = 0
        self.seen: dict[str, Any] = {}

    # ------------------------------------------------------------------ targets
    def _targets(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        t: dict[str, np.ndarray] = {}
        staged = np.zeros(len(df))
        for s in self.stages:
            ms = df[f"{s}_ms"].to_numpy(dtype=np.float64)
            staged = staged + ms
            if s == self.step_stage and self.step_knob:
                ms = ms / df[self.step_knob].to_numpy(dtype=np.float64)
            t[f"stage:{s}"] = np.log(ms)
        e2e = df["e2e_p95"].to_numpy(dtype=np.float64)
        t["tail"] = np.log(e2e / staged)  # measurement overhead + tail of the distribution
        t["latency"] = np.log(e2e)
        with np.errstate(invalid="ignore", divide="ignore"):
            t["memory"] = np.log(pd.to_numeric(df["mem_gb"], errors="coerce").to_numpy(dtype=np.float64))
            t["quality"] = np.log(np.maximum(pd.to_numeric(df["rmse"], errors="coerce").to_numpy(dtype=np.float64), QUALITY_FLOOR))
        return t

    def _target_names(self) -> list[str]:
        lat = [f"stage:{s}" for s in self.stages] + ["tail"] if self.cfg.structured else ["latency"]
        return lat + ["memory", "quality"]

    def _x(self, x: np.ndarray, target: str) -> np.ndarray:
        cols = self.columns.get(target)
        return x if cols is None else x[:, cols]

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, calibrate: bool = True) -> "Predictor":
        df = df.reset_index(drop=True)
        configs = df[list(self.space.names)].to_dict("records")
        x = self.feat.transform(configs)
        y = self._targets(df)
        n = len(df)
        self.n_train = n
        # What the data covers: trees cannot extrapolate to a knob value they never saw, and the
        # bootstrap spread does not reveal that -- predict() widens the uncertainty there instead.
        self.seen = {}
        for knob in self.space.knobs:
            values = [c[knob.name] for c in configs]
            self.seen[knob.name] = (min(values), max(values)) if _is_numeric(knob.values) else set(values)
        rng = np.random.default_rng(self.cfg.seed)
        self.members = []
        for m in range(self.cfg.n_members):
            # member 0 sees all data; the others a bootstrap resample (spread = epistemic uncertainty)
            idx = None if (m == 0 or n < 4) else rng.integers(0, n, n)
            self.members.append({name: _Regressor(self.cfg, self.cfg.seed + 17 * m).fit(self._x(x, name), y[name], idx) for name in self._target_names()})
        # Additive companion: it assumes every knob acts on its own. Where it and the interaction-aware
        # trees disagree, the data has not yet settled how those knob values combine (e.g. a compile
        # mode never measured together with this precision) -- predict() treats that gap as uncertainty.
        self.companion = None
        if self.cfg.disagreement and n >= 6:
            self.companion = {name: _Regressor(self.cfg, self.cfg.seed + 5, additive=True).fit(self._x(x, name), y[name]) for name in self._target_names()}
        self.sigma = {k: self.cfg.default_sigma for k in self.METRICS}
        if calibrate and n >= 6:
            self.sigma.update(self._cv_sigma(x, y, df))
        return self

    def _cv_sigma(self, x: np.ndarray, y: dict[str, np.ndarray], df: pd.DataFrame) -> dict[str, float]:
        """Log-space RMS error of held-out predictions (k-fold), per constrained metric."""
        n = len(df)
        k = min(4, n)
        folds = np.array_split(np.random.default_rng(self.cfg.seed + 1).permutation(n), k)
        err: dict[str, list[float]] = {m: [] for m in self.METRICS}
        steps = df[self.step_knob].to_numpy(dtype=np.float64) if self.step_knob else np.ones(n)
        for hold in folds:
            train = np.setdiff1d(np.arange(n), hold)
            member = {name: _Regressor(self.cfg, self.cfg.seed + 991).fit(self._x(x[train], name), y[name][train]) for name in self._target_names()}
            pred = self._compose([member], x[hold], steps[hold])
            for metric in self.METRICS:
                err[metric] += list(pred[metric][0] - y[metric][hold])
        # shrink towards the default when few points back the estimate
        w = n / (n + 10.0)
        out = {}
        for m, e in err.items():
            e = np.asarray(e, dtype=np.float64)
            e = e[np.isfinite(e)]
            out[m] = float(math.sqrt(w * np.mean(np.square(e)) + (1 - w) * self.cfg.default_sigma**2)) if len(e) else self.cfg.default_sigma
        return out

    # ------------------------------------------------------------------ predict
    def _compose(self, members: list[dict[str, _Regressor]], x: np.ndarray, steps: np.ndarray) -> dict[str, np.ndarray]:
        """Per-member log predictions [n_members, n] of every metric (+ stage latencies in ms)."""
        out: dict[str, list[np.ndarray]] = {"latency": [], "memory": [], "quality": []}
        stage_ms: dict[str, list[np.ndarray]] = {s: [] for s in self.stages}
        for member in members:
            if self.cfg.structured:
                total = np.zeros(len(x))
                for s in self.stages:
                    ms = np.exp(member[f"stage:{s}"].predict(self._x(x, f"stage:{s}")))
                    if s == self.step_stage and self.step_knob:
                        ms = ms * steps
                    stage_ms[s].append(ms)
                    total = total + ms
                out["latency"].append(np.log(total) + member["tail"].predict(self._x(x, "tail")))
            else:
                out["latency"].append(member["latency"].predict(self._x(x, "latency")))
            out["memory"].append(member["memory"].predict(self._x(x, "memory")))
            out["quality"].append(member["quality"].predict(self._x(x, "quality")))
        res = {k: np.asarray(v) for k, v in out.items()}
        if self.cfg.structured:
            res.update({f"stage:{s}": np.asarray(v) for s, v in stage_ms.items()})
        return res

    def predict(self, configs: Sequence[Config]) -> pd.DataFrame:
        """One row per config: point predictions, log-space mean/std per metric, stage breakdown."""
        if not self.members:
            raise RuntimeError("fit() first")
        x = self.feat.transform(configs)
        steps = np.array([float(c[self.step_knob]) for c in configs]) if self.step_knob else np.ones(len(configs))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comp = self._compose(self.members, x, steps)
            alt = self._compose([self.companion], x, steps) if self.companion is not None else None
        unseen = self.unseen_levels(configs)
        out: dict[str, Any] = {"unseen_levels": unseen}
        for metric, col in self.METRICS.items():
            mu, sd_ens = comp[metric].mean(0), comp[metric].std(0)
            gap = np.nan_to_num(mu - alt[metric][0]) if alt is not None else 0.0
            sd = np.sqrt(sd_ens**2 + self.sigma[metric] ** 2 + unseen * self.cfg.unseen_sigma**2 + gap**2)
            out[f"{metric}_mu"], out[f"{metric}_sd"] = mu, sd
            out[col] = np.exp(mu)
            out[f"{col}_lo"], out[f"{col}_hi"] = np.exp(mu - 1.2816 * sd), np.exp(mu + 1.2816 * sd)  # 80 % interval
        if self.cfg.structured:
            for s in self.stages:
                out[f"{s}_ms"] = comp[f"stage:{s}"].mean(0)
        return pd.DataFrame(out)

    def unseen_levels(self, configs: Sequence[Config]) -> np.ndarray:
        """Per config: how many of its knob values lie outside what the training data covered
        (categorical: value never measured; numeric: outside the measured range)."""
        out = np.zeros(len(configs))
        for name, seen in self.seen.items():
            if isinstance(seen, tuple):
                lo, hi = seen
                out += np.array([not (lo <= c[name] <= hi) for c in configs], dtype=float)
            else:
                out += np.array([c[name] not in seen for c in configs], dtype=float)
        return out

    def log_prob_within(self, pred: pd.DataFrame, limits: dict[str, float | None]) -> np.ndarray:
        """log P(all constrained metrics <= their limit), treating the metrics as independent.

        Kept in log space so that candidates can still be ranked when every probability is tiny
        (a very tight goal early in a search)."""
        logp = np.zeros(len(pred))
        for metric, limit in limits.items():
            if limit is None:
                continue
            if metric not in self.METRICS:
                raise KeyError(metric)
            lim = max(float(limit), QUALITY_FLOOR) if metric == "quality" else float(limit)
            z = (math.log(lim) - pred[f"{metric}_mu"].to_numpy()) / pred[f"{metric}_sd"].to_numpy()
            # an unmeasurable metric (NaN prediction) can never be shown to hold
            logp = logp + np.where(np.isfinite(z), log_ndtr(np.nan_to_num(z)), -np.inf)
        return logp

    def prob_within(self, pred: pd.DataFrame, limits: dict[str, float | None]) -> np.ndarray:
        return np.exp(self.log_prob_within(pred, limits))


def evaluate(pred: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float]:
    """Held-out accuracy: MAPE (%) per metric, plus the rank correlation of latency."""
    out: dict[str, float] = {}
    for metric, col in Predictor.METRICS.items():
        t, p = truth[col].to_numpy(dtype=np.float64), pred[col].to_numpy(dtype=np.float64)
        if metric == "quality":
            t, p = np.maximum(t, QUALITY_FLOOR), np.maximum(p, QUALITY_FLOOR)
            out["quality_log10_mae"] = float(np.mean(np.abs(np.log10(p) - np.log10(t))))
        else:
            out[f"{metric}_mape"] = float(np.mean(np.abs(p - t) / t) * 100)
            out[f"{metric}_p90ape"] = float(np.percentile(np.abs(p - t) / t, 90) * 100)
    t, p = truth["e2e_p95"].to_numpy(dtype=np.float64), pred["e2e_p95"].to_numpy(dtype=np.float64)
    out["latency_spearman"] = float(pd.Series(t).corr(pd.Series(p), method="spearman"))
    return out
