"""Local web UI: set a goal, get recommended configs, verify them by measurement.

`mode="live"` measures on the real GPU through a worker process; `mode="replay"` answers from the
recorded sweep (instant, for machines without the GPU). The page always shows which one is active.
"""

from __future__ import annotations

import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..adapters import STAGE_LABELS, feature_fn_for, make_adapter
from ..session import TuningSession, _clean
from ..store import MeasurementStore, latest_ok
from ..tuner import Goal, LiveOracle, ReplayOracle

STATIC = Path(__file__).parent / "static"


class GoalIn(BaseModel):
    latency_ms: float | None = None
    memory_gb: float | None = None
    quality_rmse: float | None = None
    objective: str = "latency"

    def to_goal(self) -> Goal:
        if self.objective not in ("latency", "memory", "quality"):
            raise HTTPException(422, "objective must be latency, memory or quality")
        for name in ("latency_ms", "memory_gb", "quality_rmse"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                raise HTTPException(422, f"{name} must be positive")
        return Goal(self.latency_ms, self.memory_gb, self.quality_rmse, self.objective)


class ResetIn(BaseModel):
    goal: GoalIn
    keep_history: bool = False


class MeasureIn(BaseModel):
    config: dict[str, Any]


class TuneIn(BaseModel):
    budget: int = 12
    stop_at_first: bool = False
    patience: int = 6


class Job:
    """One background action at a time (a measurement or an automatic tuning run)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state: dict[str, Any] = {"running": False, "kind": None, "message": "", "error": None, "done": 0, "total": 0, "started": None}
        self.cancel = threading.Event()

    def start(self, kind: str, total: int, target, *args) -> None:
        with self.lock:
            if self.state["running"]:
                raise HTTPException(409, "다른 작업이 실행 중입니다.")
            self.cancel.clear()
            self.state = {"running": True, "kind": kind, "message": "", "error": None, "done": 0, "total": total, "started": time.time()}

        def run() -> None:
            try:
                target(*args)
            except Exception as exc:  # noqa: BLE001 - shown in the UI
                self.state["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                self.state["running"] = False

        threading.Thread(target=run, daemon=True).start()


def create_app(data_dir: str, mode: str = "replay", use_prior: bool = False) -> FastAPI:
    if mode not in ("live", "replay"):
        raise ValueError("mode must be 'live' or 'replay'")
    store = MeasurementStore(data_dir)
    meta = store.meta()
    adapter_name = meta.get("adapter", "smolvla")
    adapter_kwargs = meta.get("adapter_kwargs", {})
    space = make_adapter(adapter_name, **adapter_kwargs).space()
    table = latest_ok(store.frame(space))
    stages = tuple(meta.get("stages", ("vision", "prefill", "action")))
    feature_fn = feature_fn_for(adapter_name, meta.get("model"))
    stock = next(iter(store.records("stock")[::-1]), None)

    runner = None
    if mode == "live":
        from ..runner import Runner

        runner = Runner(adapter_name, adapter_kwargs, store=MeasurementStore(Path(data_dir) / "live"), session=f"ui-{int(time.time())}")
        oracle: Any = LiveOracle(runner)
    else:
        if not len(table):
            raise RuntimeError(f"replay mode needs measurements in {data_dir}; run `robotune sweep` first or use --mode live")
        oracle = ReplayOracle(table, space)

    prior = table if use_prior and len(table) else None
    session = TuningSession(space, feature_fn, stages, oracle, goal=Goal(latency_ms=33.3, memory_gb=None, quality_rmse=0.03), prior=prior)
    job = Job()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if runner is not None:  # stop the measurement worker with the server
            runner.close()

    app = FastAPI(title="RoboTune MVP", docs_url=None, redoc_url=None, lifespan=lifespan)

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        hw = (runner.ready or {}).get("hardware") if runner and runner.ready else meta.get("hardware", {})
        return {
            "mode": mode,
            "use_prior": prior is not None,
            "model": meta.get("model", {}),
            "hardware": hw or meta.get("hardware", {}),
            "software": meta.get("software", {}),
            "stages": [{"id": s, "label": STAGE_LABELS.get(s, s)} for s in stages],
            "space": space.describe(),
            "space_size": len(space),
            "default": space.default(),
            "dataset": {"n_configs": int(len(table)), "dir": str(data_dir)},
            "stock": {"e2e_p50": stock["latency_ms"]["e2e"]["p50"], "e2e_p95": stock["latency_ms"]["e2e"]["p95"]} if stock else None,
            "policy_spread_rmse": 0.07,
        }

    @app.get("/api/session")
    def get_session() -> dict[str, Any]:
        return {**session.summary(), "job": dict(job.state)}

    @app.post("/api/session/reset")
    def reset(body: ResetIn) -> dict[str, Any]:
        if job.state["running"]:
            raise HTTPException(409, "실행 중인 작업이 끝난 뒤 다시 시도하세요.")
        session.reset(body.goal.to_goal(), keep_history=body.keep_history)
        return session.summary()

    @app.post("/api/recommend")
    def recommend(k: int = 5) -> dict[str, Any]:
        return session.recommend(max(1, min(k, 20)))

    @app.post("/api/measure")
    def measure(body: MeasureIn) -> dict[str, Any]:
        try:
            cfg = space.validate(body.config)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

        def work() -> None:
            job.state["message"] = "설정을 적용하고 실측하는 중…"
            session.measure(cfg, source="manual")
            job.state["done"] = 1

        job.start("measure", 1, work)
        return {"started": True}

    @app.post("/api/tune")
    def tune(body: TuneIn) -> dict[str, Any]:
        budget = max(1, min(body.budget, 200))

        def work() -> None:
            for i in range(budget):
                if job.cancel.is_set():
                    job.state["message"] = "사용자가 중단했습니다."
                    return
                job.state["message"] = f"{i + 1}/{budget}번째 설정을 추천·실측하는 중…"
                row = session.step()
                job.state["done"] = i + 1
                if row is None:
                    job.state["message"] = "더 측정할 설정이 없습니다."
                    return
                if body.stop_at_first and row.get("feasible"):
                    job.state["message"] = f"{row['trial']}번째 측정에서 목표를 충족하는 설정을 찾았습니다."
                    return
                why = session.should_stop(patience=body.patience)
                if why:
                    job.state["message"] = why
                    return
            job.state["message"] = f"측정 예산 {budget}회를 모두 사용했습니다."

        job.start("tune", budget, work)
        return {"started": True}

    @app.post("/api/job/cancel")
    def cancel() -> dict[str, Any]:
        job.cancel.set()
        return {"ok": True}

    @app.get("/api/predict")
    def predict(key: str) -> dict[str, Any]:
        try:
            cfg = space.parse_key(key)
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc
        pred = session.predict([cfg])
        return {"config": cfg, "pred": pred[0] if pred else None}

    @app.exception_handler(Exception)
    async def on_error(_request, exc: Exception) -> JSONResponse:  # pragma: no cover - last resort
        return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.state.session, app.state.runner, app.state.job = session, runner, job
    return app


__all__ = ["create_app", "_clean"]
