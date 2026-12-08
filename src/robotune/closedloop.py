"""Closed-loop evaluation: does the robot still complete its tasks when the policy runs with this config?

The offline quality measure (deviation of the action chunk from the reference config) is cheap but
is not what a deployment cares about. Here the policy drives LIBERO tasks in the simulator and the
metric is the task success rate. Two things of a real control loop are modelled:

* **Chunk execution.** After every inference the robot executes `n_action_steps` actions of the
  predicted chunk before it observes and plans again.
* **Inference time.** The simulator has no clock of its own, so the measured latency of the config
  is turned into control ticks: an inference that takes longer than one control period blocks the
  robot, which holds its pose for the extra ticks. Those ticks count against the episode's time limit.

Simulators run in worker processes (CPU physics, EGL rendering); the policy stays in the calling
process, so inference is serial and the simulators step in parallel.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from multiprocessing.connection import wait
from typing import Any, Sequence

import numpy as np

from .space import Config

CONTROL_HZ = 20.0  # LIBERO / robosuite control rate the checkpoint was trained at


@dataclass(frozen=True)
class Episode:
    task_id: int
    init_id: int


def episode_set(n_tasks: int = 10, inits_per_task: int = 3) -> list[Episode]:
    """Fixed evaluation episodes: the first `inits_per_task` benchmark initial states of every task."""
    return [Episode(t, i) for t in range(n_tasks) for i in range(inits_per_task)]


def pause_ticks(latency_ms: float, control_hz: float = CONTROL_HZ) -> int:
    """Control ticks the robot is blocked per inference beyond the one a control period allows for."""
    return max(0, math.ceil(latency_ms * control_hz / 1000.0 - 1e-9) - 1)


def reaction_ms(n_action_steps: int, latency_ms: float, control_hz: float = CONTROL_HZ) -> float:
    """Worst-case age of the observation an executed action is based on: the executed part of the
    chunk plus the inference that produced it."""
    return n_action_steps * 1000.0 / control_hz + latency_ms


def _env_worker(conn, suite_name: str, image_size: int) -> None:
    """Simulator process: one episode at a time, driven by (reset | act | close) messages."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        from lerobot.sim.integrations.libero import LiberoEnv, canonical_observation
        from libero.libero import benchmark

        suite = benchmark.get_benchmark_dict()[suite_name]()
        envs: dict[int, Any] = {}
        env, ticks, max_ticks, grip = None, 0, 0, -1.0
        conn.send(("ready", len(suite.tasks)))
        while True:
            msg = conn.recv()
            if msg[0] == "close":
                break
            if msg[0] == "reset":
                _, task_id, init_id = msg
                if task_id not in envs:
                    envs[task_id] = LiberoEnv(suite, task_id, suite_name, obs_type="pixels_agent_pos", observation_width=image_size, observation_height=image_size)
                env = envs[task_id]
                env.init_state_id = init_id
                obs, _ = env.reset(seed=init_id)
                ticks, max_ticks, grip = 0, env._max_episode_steps, -1.0
                conn.send(("obs", canonical_observation(obs), env.task_description))
            elif msg[0] == "act":
                _, actions, hold = msg
                done = success = False
                hold_action = np.array([0, 0, 0, 0, 0, 0, grip], dtype=np.float32)  # keep the pose and the gripper command
                steps = [hold_action] * int(hold) + [np.asarray(a, dtype=np.float32) for a in actions]
                for a in steps:
                    obs, _, terminated, _, info = env.step(a)
                    ticks += 1
                    grip = float(a[6])
                    if info.get("is_success"):
                        done = success = True
                        break
                    if terminated or ticks >= max_ticks:
                        done = True
                        break
                conn.send(("done", bool(success), ticks) if done else ("obs", canonical_observation(obs), env.task_description))
    except BaseException as exc:  # noqa: BLE001 - report to the parent, which decides
        import traceback

        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}", traceback.format_exc()[-2000:]))
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()


class EnvPool:
    """Simulator worker processes for one LIBERO task suite."""

    def __init__(self, suite: str = "libero_object", workers: int = 10, image_size: int = 256, start_timeout: float = 600.0):
        self.suite, self.image_size = suite, image_size
        ctx = mp.get_context("spawn")  # a clean interpreter: no CUDA or EGL state inherited from the parent
        self.procs, self.conns = [], []
        for _ in range(workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_env_worker, args=(child, suite, image_size), daemon=True)
            proc.start()
            child.close()
            self.procs.append(proc)
            self.conns.append(parent)
        self.n_tasks = 0
        for conn in self.conns:
            if not conn.poll(start_timeout):
                raise RuntimeError("simulator worker did not start")
            msg = conn.recv()
            if msg[0] != "ready":
                raise RuntimeError(f"simulator worker failed: {msg[1:]}")
            self.n_tasks = msg[1]

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(("close",))
            except Exception:  # noqa: BLE001
                pass
        for proc in self.procs:
            proc.join(timeout=20)
            if proc.is_alive():
                proc.kill()

    def __enter__(self) -> "EnvPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def rollout(adapter, config: Config, episodes: Sequence[Episode], pool: EnvPool, hold_ticks: int = 0) -> dict[str, Any]:
    """Run the episodes with the config the adapter is set up for. Returns per-episode outcomes and totals."""
    k = int(config.get("n_action_steps", 10))
    pending = list(enumerate(episodes))
    active: dict[Any, dict[str, int]] = {}
    results: list[dict[str, Any] | None] = [None] * len(episodes)
    n_infer, infer_s = 0, 0.0
    t_begin = time.perf_counter()

    def start(conn) -> None:
        if pending:
            idx, ep = pending.pop(0)
            conn.send(("reset", ep.task_id, ep.init_id))
            active[conn] = {"idx": idx, "chunk": 0}

    for conn in pool.conns:
        start(conn)
    while active:
        for conn in wait(list(active)):
            msg = conn.recv()
            state = active[conn]
            if msg[0] == "obs":
                # the same noise for the same (episode, re-plan index) whatever the config: paired comparisons
                obs = adapter.make_obs(msg[1], msg[2], noise_seed=1_000_003 * state["idx"] + state["chunk"])
                state["chunk"] += 1
                t0 = time.perf_counter()
                actions = adapter.env_actions(adapter.infer_obs(obs, config))[:k]
                infer_s += time.perf_counter() - t0
                n_infer += 1
                conn.send(("act", actions.astype(np.float32), hold_ticks))
            elif msg[0] == "done":
                results[state["idx"]] = {"success": msg[1], "ticks": msg[2], "replans": state["chunk"]}
                del active[conn]
                start(conn)
            else:
                raise RuntimeError(f"simulator worker failed: {msg[1:]}")
    done = [r for r in results if r is not None]
    n, wins = len(done), sum(r["success"] for r in done)
    return {
        "episodes": done,
        "n": n,
        "success": wins / n,
        # smoothed so that 0 failures out of n is not "exactly zero" (keeps the log target bounded)
        "fail_rate": (n - wins + 0.5) / (n + 1.0),
        "ticks_mean": float(np.mean([r["ticks"] for r in done])),
        "n_infer": n_infer,
        "infer_s": infer_s,
        "rollout_s": time.perf_counter() - t_begin,
        "hold_ticks": hold_ticks,
        "n_action_steps": k,
    }
