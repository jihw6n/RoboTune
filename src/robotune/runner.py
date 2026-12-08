"""Drives measurement workers: single trials for the tuner and full sweeps for dataset collection."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

from .adapters import make_adapter
from .env import work_dir
from .profiler import Protocol
from .space import Config, ConfigSpace
from .store import MeasurementStore, new_id

EventHook = Callable[[dict[str, Any]], None]


class WorkerError(RuntimeError):
    pass


class Worker:
    """One measurement subprocess (model loaded once, many configs measured)."""

    def __init__(self, adapter: str = "smolvla", adapter_kwargs: dict | None = None, log_path: Path | None = None, ready_timeout: float = 900.0):
        self.log_path = log_path or (work_dir() / "logs" / f"worker-{new_id()}.log")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "robotune.worker", "--adapter", adapter, "--adapter-kwargs", json.dumps(adapter_kwargs or {})],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            bufsize=1,
        )
        self._events: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.ready = self._next(ready_timeout)
        if self.ready.get("event") != "ready":
            self.close()
            raise WorkerError(f"worker failed to start: {self.ready.get('error')}\n{self.ready.get('trace', '')}\nlog: {self.log_path}")

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if line:
                try:
                    self._events.put(json.loads(line))
                except json.JSONDecodeError:
                    self._events.put({"event": "noise", "line": line})
        self._events.put({"event": "eof"})

    def _next(self, timeout: float) -> dict[str, Any]:
        try:
            return self._events.get(timeout=timeout)
        except queue.Empty:
            return {"event": "timeout", "error": f"no event from worker for {timeout:.0f}s"}

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def request(self, cmd: dict[str, Any], on_event: EventHook | None = None, timeout: float = 1800.0) -> list[dict[str, Any]]:
        """Send one command; return the records it produced."""
        if not self.alive:
            raise WorkerError(f"worker is not running (log: {self.log_path})")
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()
        records: list[dict[str, Any]] = []
        while True:
            ev = self._next(timeout)
            kind = ev.get("event")
            if on_event:
                on_event(ev)
            if kind == "result":
                records.append(ev["record"])
            elif kind == "done":
                return records
            elif kind in ("fatal", "eof", "timeout"):
                self.close(kill=True)
                err = WorkerError(f"worker stopped ({kind}): {ev.get('error', '')} (log: {self.log_path})")
                err.records = records  # type: ignore[attr-defined]
                raise err
            elif kind == "error":
                err_text = ev.get("error", "")
                # the worker follows an error with "done"; surface it after draining
                done = self._next(timeout)
                if on_event:
                    on_event(done)
                raise WorkerError(f"worker command failed: {err_text}\n{ev.get('trace', '')}")

    def close(self, kill: bool = False) -> None:
        if self.proc.poll() is None:
            try:
                if kill:
                    self.proc.kill()
                else:
                    assert self.proc.stdin is not None
                    self.proc.stdin.write(json.dumps({"op": "exit"}) + "\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        try:
            self._log.close()
        except Exception:  # noqa: BLE001
            pass


class Runner:
    """Measures configs on the real device. Used by the live tuner, the CLI and the sweep."""

    def __init__(
        self,
        adapter: str = "smolvla",
        adapter_kwargs: dict | None = None,
        store: MeasurementStore | None = None,
        protocol: Protocol | None = None,
        session: str | None = None,
        save_actions: bool = False,
    ):
        self.adapter_name, self.adapter_kwargs = adapter, adapter_kwargs or {}
        self.space: ConfigSpace = make_adapter(adapter, **self.adapter_kwargs).space()
        self.store, self.protocol = store, protocol or Protocol()
        self.session = session or f"s-{new_id()}"
        self.save_actions = save_actions
        self._worker: Worker | None = None
        self._cold: dict[str, float] = {}
        self.ready: dict[str, Any] | None = None

    # ---- worker lifecycle
    def worker(self, fresh: bool = False) -> Worker:
        if fresh and self._worker is not None:
            self._worker.close()
            self._worker = None
        if self._worker is None or not self._worker.alive:
            self._worker = Worker(self.adapter_name, self.adapter_kwargs)
            self.ready = self._worker.ready
            if self.store is not None:
                self.store.write_meta(
                    {
                        "adapter": self.adapter_name,
                        "adapter_kwargs": self.adapter_kwargs,
                        "model": self.ready["describe"],
                        "hardware": self.ready["hardware"],
                        "software": self.ready["software"],
                        "stages": self.ready["stages"],
                        "space": self.space.describe(),
                        "reference": self.ready["reference"],
                        "default": self.space.default(),
                    }
                )
        return self._worker

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def __enter__(self) -> "Runner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- measuring
    def _group_cmd(self, configs: list[Config], warm_only: bool = False) -> dict[str, Any]:
        cmd: dict[str, Any] = {"op": "group", "configs": configs, "protocol": self.protocol.to_dict(), "warm_only": warm_only}
        if self.save_actions and not warm_only:
            cmd["actions_dir"] = str(work_dir() / "actions" / self.session)
        return cmd

    def _finish(self, rec: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        rec = {**rec, "session": self.session, **(extra or {})}
        if rec.get("kind") == "config":
            cold = self._cold.get(self.space.load_key(rec["config"]))
            if cold is not None:
                rec.setdefault("cost_s", {})["compile_cold"] = cold
        return self.store.append(rec) if self.store is not None else rec

    def measure(self, configs: Iterable[Config], on_record: EventHook | None = None, fresh_per_group: bool = False, extra: dict | None = None) -> list[dict[str, Any]]:
        """Measure configs (grouped by load-level knobs). Failures come back as records with status 'failed'."""
        out: list[dict[str, Any]] = []
        for group in self.space.group_by_load([self.space.validate(c) for c in configs]).values():
            try:
                recs = self.worker(fresh=fresh_per_group).request(self._group_cmd(group))
            except WorkerError as exc:  # the worker died mid-group: keep what it produced, fail the rest
                recs = list(getattr(exc, "records", []))
                done = {r["key"] for r in recs}
                for cfg in group:
                    if self.space.key(cfg) not in done:
                        recs.append({"kind": "config", "key": self.space.key(cfg), "config": cfg, "status": "failed", "error": str(exc)[:600], "cost_s": {}})
                self._worker = None
            for rec in recs:
                rec = self._finish(rec, extra)
                out.append(rec)
                if on_record:
                    on_record(rec)
        return out

    def stock(self, n: int = 20) -> dict[str, Any]:
        recs = self.worker().request({"op": "stock", "n": n})
        return self._finish(recs[0])

    def warm(self, configs: Iterable[Config], parallel: int = 8, on_record: EventHook | None = None) -> dict[str, float]:
        """Populate the on-disk compile cache in parallel (no timing is taken, so sharing the GPU is fine).

        Returns {load_key: cold first-call seconds}; the values are attached to later records as
        `cost_s.compile_cold`, i.e. what a trial of that config costs the first time it is ever tried.
        """
        groups = list(self.space.group_by_load([self.space.validate(c) for c in configs]).values())
        if not groups:
            return {}
        shards = [groups[i::parallel] for i in range(min(parallel, len(groups)))]

        def run(shard: list[list[Config]]) -> list[dict[str, Any]]:
            worker = Worker(self.adapter_name, self.adapter_kwargs)
            recs: list[dict[str, Any]] = []
            try:
                for group in shard:
                    try:
                        recs += worker.request(self._group_cmd(group[:1], warm_only=True))
                    except WorkerError:
                        worker = Worker(self.adapter_name, self.adapter_kwargs)
            finally:
                worker.close()
            return recs

        with ThreadPoolExecutor(len(shards)) as pool:
            for recs in pool.map(run, shards):
                for rec in recs:
                    if rec.get("status") == "ok":
                        self._cold[rec["load_key"]] = rec["cost_s"]["first_call"]
                    rec = self.store.append({**rec, "session": self.session}) if self.store is not None else rec
                    if on_record:
                        on_record(rec)
        return dict(self._cold)

    def load_cold_costs(self) -> None:
        """Re-read cold compile costs recorded by earlier warm phases (for resumed sweeps)."""
        if self.store is None:
            return
        for rec in self.store.records("warm"):
            if rec.get("status") == "ok":
                self._cold[rec["load_key"]] = rec["cost_s"]["first_call"]


def sweep(
    runner: Runner,
    configs: list[Config] | None = None,
    parallel_warm: int = 8,
    restart_every: int = 12,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Measure every config of the space once (resumable): parallel compile warm-up, then serial timing."""
    space, store = runner.space, runner.store
    assert store is not None, "sweep needs a store"
    configs = [space.validate(c) for c in (configs or space.configs())]
    done = {r["key"] for r in store.records("config") if r.get("status") == "ok"}
    todo = [c for c in configs if space.key(c) not in done]
    log(f"sweep: {len(configs)} configs, {len(done & {space.key(c) for c in configs})} already measured, {len(todo)} to go")
    if not todo:
        return {"measured": 0, "failed": 0}

    runner.load_cold_costs()
    need_warm = [c for c in todo if c.get("compile", "none") != "none" and space.load_key(c) not in runner._cold]
    if need_warm:
        n_groups = len(space.group_by_load(need_warm))
        t0 = time.time()
        log(f"warm-up: compiling {n_groups} setups with {parallel_warm} parallel workers (no timing taken)")
        runner.warm(need_warm, parallel=parallel_warm)
        log(f"warm-up done in {time.time() - t0:.0f}s")

    groups = list(space.group_by_load(todo).values())
    t0, n_ok, n_fail = time.time(), 0, 0
    for gi, group in enumerate(groups):
        recs = runner.measure(group, fresh_per_group=(gi % restart_every == 0))
        n_ok += sum(r["status"] == "ok" for r in recs)
        n_fail += sum(r["status"] != "ok" for r in recs)
        ok = [r for r in recs if r["status"] == "ok"]
        head = f"[{gi + 1}/{len(groups)}] {space.load_key(group[0])}"
        if ok:
            fastest = min(ok, key=lambda r: r["latency_ms"]["e2e"]["p50"])
            eta = (time.time() - t0) / (gi + 1) * (len(groups) - gi - 1)
            log(f"{head}: {len(ok)} ok, e2e {ok[0]['latency_ms']['e2e']['p50']:.1f} ms @ steps={ok[0]['config'].get('num_steps')} .. {fastest['latency_ms']['e2e']['p50']:.1f} ms, eta {eta / 60:.1f} min")
        else:
            log(f"{head}: all {len(recs)} failed: {recs[0].get('error', '')[:160]}")
    runner.close()
    log(f"sweep finished: {n_ok} ok, {n_fail} failed in {(time.time() - t0) / 60:.1f} min")
    return {"measured": n_ok, "failed": n_fail}
