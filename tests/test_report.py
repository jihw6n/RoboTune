"""The bench -> report path on the synthetic store (tiny settings; checks plumbing, not numbers)."""

import json

import pytest

from robotune.analysis import DEFAULT_SCENARIOS, dataset_summary, run_all
from robotune.report import build_html, report_data, write_report


@pytest.fixture(scope="module")
def results_dir(store_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    run_all(
        store_dir,
        str(out),
        scenarios=DEFAULT_SCENARIOS[1:3],
        seeds=2,
        budget=8,
        n_jobs=1,
        curve_repeats=1,
        curve_sizes=(8, 16),
        curve_variants=("stage-wise", "monolithic"),
        ablation=False,
        log=lambda _m: None,
    )
    return str(out)


def test_dataset_summary_has_baselines_and_knob_effects(store_dir, space):
    s = dataset_summary(store_dir)
    assert s["n_measured"] == len(space) and s["n_failed"] == 0
    assert s["default"]["key"] == space.key(space.default())
    assert s["fastest_lossless"]["e2e_p95"] < s["default"]["e2e_p95"]
    knobs = {e["knob"] for e in s["knob_effects"]}
    assert knobs == set(space.names)
    compile_effect = next(e for e in s["knob_effects"] if e["knob"] == "compile" and e["value"] == "reduce-overhead")
    assert compile_effect["latency_ratio_median"] < 1 and compile_effect["n_pairs"] == len(space) // 3


def test_bench_outputs_and_report(store_dir, results_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOTUNE_WORK_DIR", str(tmp_path / "work"))
    data = report_data(store_dir, results_dir, focus="S3")
    assert [b["scenario"] for b in data["bench"]] == ["S2", "S3"]
    assert set(data["bench"][0]["strategies"]) == {"robotune", "ofat", "random"}
    assert set(data["success"]) == {"robotune", "ofat", "random"} and len(data["success"]["robotune"]) == 8
    assert all(0 <= v <= 1 for v in data["success"]["robotune"])
    json.dumps(data, allow_nan=False)  # strict JSON: no NaN may reach the browser

    html = build_html(data)
    assert html.startswith("<!doctype html>") and "window.RT_DATA" in html and "RTCharts" in html
    assert not build_html(data, fragment=True).startswith("<!doctype")

    out = write_report(store_dir, results_dir, str(tmp_path / "report.html"), figures=True, focus="S3")
    assert (tmp_path / "report.html").stat().st_size > 50_000
    assert len(out["figures"]) == 4 and all(__import__("os").path.getsize(f) > 5_000 for f in out["figures"])
    md = open(out["markdown"]).read()
    assert "## 탐색 효율" in md and "| S2 " in md
