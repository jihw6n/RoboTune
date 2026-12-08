"""Closed loop: recommend -> measure -> update. The same loop runs live (real device) or in replay."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .predictor import QUALITY_FLOOR, FeatureFn, Predictor, PredictorConfig
from .space import Config, ConfigSpace

METRIC_COLUMN = {"latency": "e2e_p95", "memory": "mem_gb", "quality": "rmse"}


@dataclass(frozen=True)
class Goal:
    """What the deployment needs. Unset limits are unconstrained."""

    latency_ms: float | None = None  # end-to-end p95 latency of one action-chunk inference
    memory_gb: float | None = None  # peak GPU memory (PyTorch allocated)
    quality_rmse: float | None = None  # deviation from the reference output, normalised action units
    objective: str = "latency"  # minimised among feasible configs: latency | memory | quality

    @staticmethod
    def from_control(control_hz: float, actions_per_inference: int, **kw) -> "Goal":
        """Latency budget of a robot that executes `actions_per_inference` actions of each chunk at
        `control_hz` before the next chunk must be ready (synchronous re-planning)."""
        return Goal(latency_ms=1000.0 * actions_per_inference / control_hz, **kw)

    def limits(self) -> dict[str, float | None]:
        return {"latency": self.latency_ms, "memory": self.memory_gb, "quality": self.quality_rmse}

    def violation(self, row: dict[str, Any]) -> float:
        """0 when every limit holds, otherwise the summed log-excess over the violated limits."""
        if row.get("status", "ok") != "ok":
            return math.inf
        v = 0.0
        for metric, limit in self.limits().items():
            if limit is None:
                continue
            value = row.get(METRIC_COLUMN[metric])
            if value is None or not math.isfinite(value):
                return math.inf
            if metric == "quality":
                value, limit = max(value, QUALITY_FLOOR), max(limit, QUALITY_FLOOR)
            if value > limit:
                v += math.log(value / limit)
        return v

    def feasible(self, row: dict[str, Any]) -> bool:
        return self.violation(row) == 0.0

    def objective_value(self, row: dict[str, Any]) -> float:
        return float(row[METRIC_COLUMN[self.objective]])

    def describe(self) -> str:
        parts = []
        if self.latency_ms is not None:
            parts.append(f"p95 지연 ≤ {self.latency_ms:g} ms")
        if self.memory_gb is not None:
            parts.append(f"메모리 ≤ {self.memory_gb:g} GB")
        if self.quality_rmse is not None:
            parts.append(f"출력 편차 ≤ {self.quality_rmse:g}")
        return ", ".join(parts) or "제약 없음"


class Oracle(Protocol):
    """Something that can measure configs and return flat rows (see store.flatten)."""

    def measure(self, configs: Sequence[Config]) -> list[dict[str, Any]]: ...


class ReplayOracle:
    """Answers from an exhaustively measured table, and accounts what each trial would have cost live."""

    def __init__(self, table: pd.DataFrame, space: ConfigSpace):
        self.space = space
        self.rows = {r["key"]: r for r in table.to_dict("records")}
        self.group_cost: dict[str, float] = {}
        self.group_cost_warm: dict[str, float] = {}
        for load_key, grp in table.groupby(table.apply(lambda r: space.load_key(r), axis=1)):
            setup = float(np.nanmax(grp["setup_s"])) if "setup_s" in grp else 0.0
            cold = grp["compile_cold_s"].max() if "compile_cold_s" in grp else np.nan
            first = float(np.nanmax(grp["first_call_s"])) if "first_call_s" in grp else 0.0
            self.group_cost[load_key] = setup + (float(cold) if cold == cold else first)
            self.group_cost_warm[load_key] = setup + first  # the sweep timed setups after the cache was filled
        self._seen_groups: set[str] = set()

    def reset(self) -> None:
        self._seen_groups.clear()

    def measure(self, configs: Sequence[Config]) -> list[dict[str, Any]]:
        out = []
        for c in configs:
            key = self.space.key(c)
            if key not in self.rows:
                out.append({**c, "key": key, "status": "failed", "error": "not in replay table", "trial_cost_s": 0.0})
                continue
            row = dict(self.rows[key])
            lk = self.space.load_key(c)
            cost = sum(float(row.get(k) or 0.0) for k in ("measure_s", "quality_s")) + 0.5
            warm = cost
            if lk not in self._seen_groups:  # first trial of this setup in the session pays setup + cold compile
                self._seen_groups.add(lk)
                cost += self.group_cost.get(lk, 0.0)
                warm += self.group_cost_warm.get(lk, 0.0)
            row["trial_cost_s"] = cost
            row["trial_cost_warm_s"] = warm  # same trial when the compiled code is already in the on-disk cache
            out.append(row)
        return out


class LiveOracle:
    """Measures on the real device through a Runner."""

    def __init__(self, runner, on_record: Callable[[dict], None] | None = None):
        from .store import flatten

        self.runner, self._flatten, self.on_record = runner, flatten, on_record

    def measure(self, configs: Sequence[Config]) -> list[dict[str, Any]]:
        rows = []
        for rec in self.runner.measure(list(configs)):
            row = self._flatten(rec)
            cost = rec.get("cost_s") or {}
            row["trial_cost_s"] = sum(float(cost.get(k) or 0.0) for k in ("setup", "warmup", "measure", "quality"))
            row["error"] = rec.get("error")
            rows.append(row)
            if self.on_record:
                self.on_record(row)
        return rows


# ---------------------------------------------------------------------------------------------- strategies
class Strategy:
    name = "strategy"

    def start(self, space: ConfigSpace, goal: Goal, seed: int) -> None:
        self.space, self.goal = space, goal
        self.rng = np.random.default_rng(seed)
        self.all = space.configs()
        self.keys = [space.key(c) for c in self.all]

    def propose(self, history: list[dict[str, Any]]) -> Config | None:
        raise NotImplementedError

    def _unmeasured(self, history: list[dict[str, Any]]) -> list[int]:
        done = {h["key"] for h in history}
        return [i for i, k in enumerate(self.keys) if k not in done]


class RandomSearch(Strategy):
    """Uniform sampling without replacement (after the default config)."""

    name = "random"

    def propose(self, history):
        if not history:
            return self.space.default()
        left = self._unmeasured(history)
        return self.all[int(self.rng.choice(left))] if left else None


class OneFactorAtATime(Strategy):
    """How tuning is done by hand: change one setting at a time, keep what helps, repeat.

    Starting from the default config, each knob in turn is swept over its other values; the best
    config seen so far (feasible first, then objective; otherwise smallest violation) becomes the
    new base. Passes repeat until one brings no improvement.
    """

    name = "ofat"

    def start(self, space, goal, seed):
        super().start(space, goal, seed)
        self.order = [k.name for k in space.knobs]
        self.rng.shuffle(self.order)
        self.base: Config | None = None
        self.queue: list[Config] = []
        self.knob_i = 0
        self.improved_in_pass = False

    def _merit(self, row):
        v = self.goal.violation(row)
        return (v, self.goal.objective_value(row) if v == 0 else 0.0)

    def propose(self, history):
        if not history:
            return self.space.default()
        done = {h["key"]: h for h in history}
        while True:
            if self.base is None:
                self.base = self.space.default()
            if not self.queue:
                # fold in the results of the knob just swept, then move to the next knob
                best = min((h for h in history if h.get("status", "ok") == "ok"), key=self._merit, default=None)
                if best is not None:
                    best_cfg = {n: best[n] for n in self.space.names}
                    if self.space.key(best_cfg) != self.space.key(self.base):
                        self.base, self.improved_in_pass = best_cfg, True
                if self.knob_i >= len(self.order):
                    if not self.improved_in_pass:
                        left = self._unmeasured(history)  # converged: nothing left but to keep sampling
                        return self.all[int(self.rng.choice(left))] if left else None
                    self.knob_i, self.improved_in_pass = 0, False
                knob = self.space.knob(self.order[self.knob_i])
                self.knob_i += 1
                self.queue = [{**self.base, knob.name: v} for v in knob.values if v != self.base[knob.name]]
            while self.queue:
                cand = self.queue.pop(0)
                if self.space.key(cand) not in done:
                    return cand


@dataclass
class ModelGuided(Strategy):
    """RoboTune: predictor-guided search.

    Until a feasible config has been measured, the next trial is the unmeasured config most likely
    to satisfy every limit; afterwards trials go where the expected improvement of the objective,
    weighted by that probability, is largest. Among candidates about as promising as the best one,
    the trial that is cheaper to run goes first (a setup already built this session needs no compile).
    """

    feature_fn: FeatureFn = None  # type: ignore[assignment]
    stages: Sequence[str] = ()
    predictor_config: PredictorConfig = field(default_factory=PredictorConfig)
    n_init: int = 4
    prior: pd.DataFrame | None = None  # measurements from other targets/sessions to start from
    name: str = "robotune"
    #: 0 ranks candidates by the chance of meeting the goal alone. 1 ranks them by that chance per
    #: expected second of the trial, which is the order that minimises the expected time to the
    #: first success when trials cost different amounts (a new compiled setup vs. a re-measurement).
    cost_aware: float = 1.0
    #: Cost only decides among candidates whose acquisition is within this factor of the best one.
    #: Without the window, cheap re-measurements with a small chance crowd out the trial that is
    #: actually likely to work, and noise in the cost estimate overrides real differences in chance.
    cost_window: float = 0.75
    #: Most unmeasured configs scored per trial. A space larger than this is sampled afresh every
    #: trial; the unmeasured configs of setups already built are always kept (they are cheap to run).
    max_candidates: int = 8192

    def start(self, space, goal, seed):
        super().start(space, goal, seed)
        self._index: dict[str, int] | None = None
        self.predictor: Predictor | None = None
        self.last_pred: pd.DataFrame | None = None
        self.last_scores: np.ndarray | None = None

    def _init_pick(self, history) -> Config:
        """Seed trials before a model exists: first cover knob values nobody has tried yet, then
        prefer configs that differ from everything tried in as many knobs as possible."""
        names = self.space.names
        tried = [[h[n] for n in names] for h in history]
        seen = [set(t[j] for t in tried) for j in range(len(names))]
        left = self._unmeasured(history)
        cand = [self.all[i] for i in self.rng.choice(left, size=min(len(left), 512), replace=False)]
        score = [
            (sum(c[n] not in seen[j] for j, n in enumerate(names)), min(sum(c[n] != t[j] for j, n in enumerate(names)) for t in tried))
            for c in cand
        ]
        best = max(score)
        return cand[int(self.rng.choice([i for i, sc in enumerate(score) if sc == best]))]

    def _sample_candidates(self, history, left: list[int]) -> list[int]:
        """A random subset of the unmeasured configs plus every unmeasured run-level variant of a setup built so far."""
        if self._index is None:
            self._index = {k: i for i, k in enumerate(self.keys)}
        pick = {int(i) for i in self.rng.choice(left, size=self.max_candidates, replace=False)}
        done = {h["key"] for h in history}
        run_knobs = self.space.run_knobs()
        bases = {self.space.load_key(h): {n: h[n] for n in self.space.names} for h in history}
        for base in bases.values():
            for combo in itertools.product(*(k.values for k in run_knobs)):
                key = self.space.key({**base, **{k.name: v for k, v in zip(run_knobs, combo)}})
                if key not in done:
                    pick.add(self._index[key])
        return sorted(pick)

    def fit(self, history) -> Predictor | None:
        ok = [h for h in history if h.get("status", "ok") == "ok"]
        frames = [pd.DataFrame(ok)] if ok else []
        if self.prior is not None and len(self.prior):
            frames.append(self.prior)
        if not frames:
            return None
        df = pd.concat(frames, ignore_index=True)
        if len(df) < self.predictor_config.min_fit:
            return None
        cfg = self.predictor_config
        self.predictor = Predictor(self.space, self.feature_fn, self.stages, cfg).fit(df)
        return self.predictor

    def expected_cost(self, history, candidates: Sequence[Config]) -> np.ndarray:
        """Seconds each candidate is expected to cost, learned only from the trials of this session.

        A candidate whose setup (its load-level knobs) was already built this session pays for the
        measurement alone. Opening a new setup also pays for applying and compiling it; that part is
        regressed on the load-level knob values of the setups opened so far.
        """
        load_names = [k.name for k in self.space.knobs if k.level == "load"]
        costs = [float(h.get("trial_cost_s") or 0.0) for h in history]
        seen: set[str] = set()
        reused, opened = [], []
        for h, c in zip(history, costs):
            if h.get("status", "ok") != "ok" or c <= 0:
                continue
            lk = self.space.load_key(h)
            if lk in seen:
                reused.append(c)
            else:
                seen.add(lk)
                opened.append((h, c))
        if not opened:
            return np.ones(len(candidates))
        measure = float(np.median(reused)) if reused else min(c for _, c in opened)
        extra = np.array([max(c - measure, 0.05) for _, c in opened])

        def onehot(cfgs) -> np.ndarray:
            return np.array([[float(str(c[n]) == str(v)) for n in load_names for v in self.space.knob(n).values] for c in cfgs])

        x, y = onehot([h for h, _ in opened]), np.log(extra)
        mean = float(y.mean())
        # ridge on centred log-cost; knob values never opened fall back to the mean
        w = np.linalg.solve(x.T @ x + 1.0 * np.eye(x.shape[1]), x.T @ (y - mean))
        open_cost = np.exp(onehot(candidates) @ w + mean)
        # a costly value never opened yet has no observation to learn from: fall back to the adapter's hint
        tried = {n: {str(h[n]) for h, _ in opened} for n in load_names}
        hint = np.array([
            sum(self.space.knob(n).setup_cost_s.get(c[n], 0.0) for n in load_names if str(c[n]) not in tried[n]) for c in candidates
        ])
        open_cost = np.maximum(open_cost, hint)
        new = np.array([self.space.load_key(c) not in seen for c in candidates])
        return measure + np.where(new, open_cost, 0.0)

    def score(self, history, candidates: Sequence[Config]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Predictions, P(feasible) and the (log-space) acquisition value for the given candidates."""
        assert self.predictor is not None
        pred = self.predictor.predict(candidates)
        log_pf = self.predictor.log_prob_within(pred, self.goal.limits())
        feas = [h for h in history if self.goal.feasible(h)]
        obj = self.goal.objective
        mu, sd = pred[f"{obj}_mu"].to_numpy(), pred[f"{obj}_sd"].to_numpy()
        if not feas:
            # most likely feasible first; among near-ties prefer the better predicted objective
            spread = float(np.ptp(mu)) or 1.0
            acq = log_pf + 0.05 * (mu.max() - mu) / spread
        else:
            best = math.log(max(min(self.goal.objective_value(h) for h in feas), 1e-12))
            acq = log_pf + _log_expected_improvement((best - mu) / sd, sd)
        if self.cost_aware:
            near_best = acq >= np.nanmax(acq) + math.log(self.cost_window)
            per_cost = acq - self.cost_aware * np.log(self.expected_cost(history, candidates))
            acq = np.where(near_best, per_cost, -np.inf)
        return pred, np.exp(log_pf), acq

    def propose(self, history):
        if not history:
            return self.space.default()
        left = self._unmeasured(history)
        if not left:
            return None
        n_ok = sum(h.get("status", "ok") == "ok" for h in history)
        have_prior = self.prior is not None and len(self.prior) >= self.predictor_config.min_fit
        if n_ok < self.n_init and not have_prior:
            return self._init_pick(history)
        if self.fit(history) is None:
            return self._init_pick(history)
        if len(left) > self.max_candidates:
            left = self._sample_candidates(history, left)
        cand = [self.all[i] for i in left]
        pred, pf, acq = self.score(history, cand)
        self.last_pred, self.last_scores = pred, acq
        return cand[int(np.argmax(np.nan_to_num(acq, nan=-np.inf)))]


def _log_expected_improvement(z: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """log of sd * (z * Phi(z) + phi(z)), stable for very negative z."""
    z = np.asarray(z, dtype=np.float64)
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    h = z * ndtr(z) + pdf
    far = z < -6.0  # h ~ phi(z) / z^2 there; the direct formula cancels to zero
    with np.errstate(divide="ignore", invalid="ignore"):
        log_h = np.where(far, -0.5 * z * z - 0.5 * math.log(2.0 * math.pi) - 2.0 * np.log(np.abs(z)), np.log(np.maximum(h, 1e-300)))
        return np.log(sd) + log_h


# ---------------------------------------------------------------------------------------------- loop
@dataclass
class TuneResult:
    goal: Goal
    strategy: str
    history: list[dict[str, Any]]
    first_feasible_at: int | None  # 1-based trial index of the first feasible measurement
    best: dict[str, Any] | None  # best feasible row (by objective), if any

    @property
    def trials(self) -> int:
        return len(self.history)

    def cost_s(self, upto: int | None = None, key: str = "trial_cost_s") -> float:
        return float(sum(h.get(key) or 0.0 for h in self.history[: upto or len(self.history)]))

    def best_curve(self) -> list[float]:
        """Best feasible objective after each trial (inf while none is feasible)."""
        best, out = math.inf, []
        for h in self.history:
            if self.goal.feasible(h):
                best = min(best, self.goal.objective_value(h))
            out.append(best)
        return out


def run_tuning(
    space: ConfigSpace,
    oracle: Oracle,
    strategy: Strategy,
    goal: Goal,
    budget: int = 30,
    seed: int = 0,
    stop_at_first_feasible: bool = False,
    on_trial: Callable[[int, dict[str, Any]], None] | None = None,
) -> TuneResult:
    """Run recommend -> measure -> update until the budget is spent (or the first feasible config)."""
    strategy.start(space, goal, seed)
    history: list[dict[str, Any]] = []
    first: int | None = None
    while len(history) < budget:
        cfg = strategy.propose(history)
        if cfg is None:
            break
        row = oracle.measure([cfg])[0]
        row.setdefault("key", space.key(cfg))
        for n in space.names:
            row.setdefault(n, cfg[n])
        row["feasible"] = goal.feasible(row)
        row["trial"] = len(history) + 1
        history.append(row)
        if on_trial:
            on_trial(len(history), row)
        if row["feasible"] and first is None:
            first = len(history)
            if stop_at_first_feasible:
                break
    feas = [h for h in history if h["feasible"]]
    best = min(feas, key=goal.objective_value) if feas else None
    return TuneResult(goal, strategy.name, history, first, best)
