import time

import pytest

from robotune.benchmark import load_table
from robotune.session import TuningSession
from robotune.tuner import Goal, ReplayOracle

STAGES = ("vision", "prefill", "action")


def test_store_roundtrip_matches_the_table(store_dir, table, space):
    loaded, store, sp = load_table(store_dir)
    assert len(loaded) == len(table) == len(sp)
    a = loaded.set_index("key").loc[table["key"]]
    assert a["e2e_p95"].to_numpy() == pytest.approx(table["e2e_p95"].to_numpy())
    assert a["mem_gb"].to_numpy() == pytest.approx(table["mem_gb"].to_numpy())
    assert set(a["image_size"]) == {512, 384}  # knob types survive the JSON round trip


def test_session_runs_the_loop_and_records_predictions_before_measuring(space, feature_fn, table):
    goal = Goal(latency_ms=25, quality_rmse=0.03)
    s = TuningSession(space, feature_fn, STAGES, ReplayOracle(table, space), goal=goal)
    assert s.recommend()["phase"] == "baseline"
    first = s.step()
    assert first["key"] == space.key(space.default()) and first["pred"] is None
    assert s.recommend()["phase"] == "seed"
    for _ in range(14):
        s.step()
    rec = s.recommend(5)
    assert rec["phase"] == "model" and len(rec["candidates"]) == 5
    assert all(c["key"] not in {h["key"] for h in s.history} for c in rec["candidates"])
    modelled = [h for h in s.history if h["pred"]]
    assert modelled and all(h["pred"]["e2e_p95"] > 0 for h in modelled)
    summary = s.summary()
    assert summary["n_trials"] == 15 and summary["best"] is not None
    assert summary["best"]["e2e_p95"] <= 25 and summary["best"]["rmse"] <= 0.03
    assert summary["first_feasible_at"] <= 15


def test_changing_the_goal_rejudges_history(space, feature_fn, table):
    s = TuningSession(space, feature_fn, STAGES, ReplayOracle(table, space), goal=Goal(latency_ms=500))
    for _ in range(6):
        s.step()
    assert s.summary()["n_feasible"] == 6
    s.reset(Goal(latency_ms=0.1), keep_history=True)
    assert s.summary()["n_feasible"] == 0 and s.summary()["n_trials"] == 6
    s.reset(Goal(latency_ms=500))
    assert s.summary()["n_trials"] == 0


def _wait(client, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get("/api/session").json()
        if not s["job"]["running"]:
            return s
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_web_api_replay(store_dir):
    from fastapi.testclient import TestClient

    from robotune.web.server import create_app

    client = TestClient(create_app(store_dir, mode="replay"))
    info = client.get("/api/info").json()
    assert info["mode"] == "replay" and info["space_size"] == 1008 and len(info["stages"]) == 3
    assert client.get("/").status_code == 200 and client.get("/static/app.js").status_code == 200

    goal = {"latency_ms": 25, "memory_gb": None, "quality_rmse": 0.03, "objective": "latency"}
    assert client.post("/api/session/reset", json={"goal": goal}).json()["n_trials"] == 0
    rec = client.post("/api/recommend?k=3").json()
    assert rec["phase"] == "baseline"
    assert client.post("/api/measure", json={"config": rec["candidates"][0]["config"]}).status_code == 200
    s = _wait(client)
    assert s["n_trials"] == 1 and s["baseline"] is not None

    assert client.post("/api/tune", json={"budget": 12}).status_code == 200
    s = _wait(client)
    assert s["job"]["error"] is None
    assert 2 <= s["n_trials"] <= 13 and s["best"] is not None and s["best"]["feasible"]
    rec = client.post("/api/recommend?k=4").json()
    assert rec["phase"] == "model" and rec["candidates"][0]["pred"]["p_feasible"] >= 0

    assert client.post("/api/measure", json={"config": {"precision": "int8"}}).status_code == 422
    bad = {**goal, "latency_ms": -1}
    assert client.post("/api/session/reset", json={"goal": bad}).status_code == 422
