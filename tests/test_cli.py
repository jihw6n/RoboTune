import json

from robotune.cli import build_parser, main


def test_tune_replay_writes_a_trial_log(store_dir, tmp_path, capsys):
    out = tmp_path / "tune.json"
    code = main(["tune", "--data", store_dir, "--latency", "25", "--quality", "0.03", "--budget", "10", "--out", str(out)])
    assert code == 0
    log = json.loads(out.read_text())
    assert log["mode"] == "replay" and log["goal"]["latency"] == 25
    assert 1 <= len(log["history"]) <= 10 and log["history"][0]["trial"] == 1
    assert any(h["feasible"] for h in log["history"])
    text = capsys.readouterr().out
    assert "목표" in text and "최선 설정" in text


def test_tune_with_control_rate_and_baseline_strategy(store_dir, capsys):
    assert main(["tune", "--data", store_dir, "--control-hz", "20", "--quality", "0.05", "--strategy", "ofat", "--budget", "6"]) == 0
    assert "50 ms" in capsys.readouterr().out  # 1 action per inference at 20 Hz


def test_parser_lists_every_command():
    sub = next(a for a in build_parser()._actions if a.dest == "cmd")
    assert {"sweep", "measure", "env", "profile", "tune", "serve", "bench", "report", "repeat"} <= set(sub.choices)
