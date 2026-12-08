"""Static results report (`robotune report`): one self-contained HTML page plus PNG figures."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .adapters import STAGE_LABELS
from .analysis import STRATEGY_LABELS
from .benchmark import load_table
from .util import jsonable

STATIC = Path(__file__).parent / "web" / "static"
FOCUS_DEFAULT = "S7"


def _stage_rows(data_dir: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """A few named configs that show where the time goes and which knob removes it."""
    table, _store, space = load_table(data_dir)
    idx = table.set_index("key")
    stages = summary["stages"]
    default = space.default()
    picks: list[tuple[str, str, dict]] = [("기준 설정", "LeRobot 기본과 같은 연산", default)]
    for label, sub, over in (
        ("정밀도만 변경", "BF16", {"precision": "bf16"}),
        ("컴파일만 변경", "torch.compile + CUDA Graph", {"compile": "reduce-overhead"}),
    ):
        picks.append((label, sub, {**default, **over}))
    lossless = summary.get("fastest_lossless")
    if lossless:
        picks.append(("최선 설정 (편차 ≤ 0.005)", "", {n: lossless[n] for n in space.names}))
    loose = table[table["rmse"] <= 0.03].sort_values("e2e_p95")
    if len(loose):
        picks.append(("최선 설정 (편차 ≤ 0.03)", "", {n: loose.iloc[0][n] for n in space.names}))
    rows, seen = [], set()
    for label, sub, cfg in picks:
        key = space.key(space.validate(cfg))
        if key in seen or key not in idx.index:
            continue
        seen.add(key)
        r = idx.loc[key]
        rows.append(
            {
                "label": label,
                "sub": sub,
                "key": key,
                "config": space.validate(cfg),
                "values": {s: float(r[f"{s}_ms"]) for s in stages},
                "e2e_p95": float(r["e2e_p95"]),
                "mem_gb": float(r["mem_gb"]),
                "rmse": float(r["rmse"]),
            }
        )
    return rows


def _count(v: float) -> str:
    """A number of measurements. Medians over an even number of runs can be x.5; show that instead of rounding."""
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"


def report_data(data_dir: str, results_dir: str, focus: str = FOCUS_DEFAULT) -> dict[str, Any]:
    res = Path(results_dir)
    summary = json.loads((res / "summary.json").read_text())
    curve = pd.read_csv(res / "learning_curve.csv")
    bench = pd.read_csv(res / "benchmark_summary.csv")
    scenarios = {s["scenario"]: s for s in json.loads((res / "scenarios.json").read_text())}
    curves = json.loads((res / "benchmark_curves.json").read_text())
    traces = json.loads((res / "traces.json").read_text())
    meta = json.loads((res / "bench_meta.json").read_text())

    curve_mean = curve.groupby(["variant", "n_train"], as_index=False).mean(numeric_only=True)
    curve_out = {v: g.drop(columns=["variant", "rep"], errors="ignore").to_dict("records") for v, g in curve_mean.groupby("variant")}

    bench_out, ablation = [], []
    for sc, g in bench.groupby("scenario", sort=False):
        st = scenarios[sc]
        strategies = {r["strategy"]: {k: r[k] for k in r.index if k not in ("scenario", "strategy")} for _, r in g.iterrows()}
        bench_out.append({"scenario": sc, "label": st["label"], "frac_feasible": st["frac_feasible"], "n_feasible": st["n_feasible"], "optimum": st["optimum"], "strategies": strategies})
        if "robotune-mono" in strategies:
            ablation.append({"label": f"{sc} {st['label']}", "stage": strategies.get("robotune"), "mono": strategies["robotune-mono"], "nocost": strategies.get("robotune-nocost")})
    runs = pd.read_csv(res / "benchmark_runs.csv")
    budget = int(meta["budget"])
    success = {
        st: [float((g["first_feasible"] <= k).mean()) for k in range(1, budget + 1)]  # NaN (never found) compares False
        for st, g in runs.groupby("strategy")
    }
    pooled = {}
    for st, g in runs.groupby("strategy"):  # all scenarios x seeds together; "not found" counts as budget + 1
        ff = g["first_feasible"].fillna(budget + 1)
        pooled[st] = {
            "runs": int(len(g)),
            "trials_median": float(ff.median()),
            "trials_max": float(ff.max()),
            "within_10": float((ff <= 10).mean()),
            "success_rate": float((ff <= budget).mean()),
            "cost_median_s": float(g["cost_to_first_s"].median()),
            "cost_median_warm_s": float(g["cost_to_first_warm_s"].median()) if "cost_to_first_warm_s" in g else None,
        }
    if focus not in scenarios or not any(b["scenario"] == focus for b in bench_out):
        focus = bench_out[-1]["scenario"] if bench_out else focus
    return jsonable(
        {
            "summary": summary,
            "stages": [{"id": s, "label": STAGE_LABELS.get(s, s)} for s in summary["stages"]],
            "stage_rows": _stage_rows(data_dir, summary),
            "curve": curve_out,
            "bench": bench_out,
            "ablation": ablation,
            "curves": curves,
            "success": success,
            "pooled": pooled,
            "traces": traces,
            "meta": meta,
            "labels": STRATEGY_LABELS,
            "focus": focus,
        }
    )


BODY = """
<div class="page">
  <header class="top">
    <h1>RoboTune MVP 실측 결과</h1>
    <p class="lede">로봇 VLA 모델을 목표 GPU에 올릴 때 실행 설정을 일일이 바꿔 가며 재는 대신, 몇 개만 실측해 학습한 예측기가 지연·메모리·출력 편차를 예측해 후보를 추천하고 실측으로 검증하는 도구입니다. 이 문서의 수치는 모두 아래 장치에서 직접 잰 값입니다.</p>
    <div class="meta-row" id="meta"></div>
  </header>

  <section aria-labelledby="s-tiles"><h2 id="s-tiles">한눈에 보기</h2><div class="tiles" id="tiles"></div></section>

  <section aria-labelledby="s-setup">
    <div class="section-head"><h2 id="s-setup">무엇을 어떻게 쟀나</h2>
      <p class="muted">모델 가중치와 구조는 건드리지 않고 실행 설정만 바꿉니다. 아래 설정 공간의 모든 조합을 한 번씩 실측해, 예측과 탐색을 정확히 채점할 정답표로 썼습니다.</p></div>
    <div class="card" id="setup"></div>
    <div class="card" id="knobs"></div>
  </section>

  <section aria-labelledby="s-stage">
    <div class="section-head"><h2 id="s-stage">단계별 병목</h2>
      <p class="muted">추론 1회를 Vision Encoder, LLM Prefill, Action Expert로 나눠 잰 시간입니다. 병목 단계는 설정에 따라 바뀝니다. 기준 설정에서는 Action Expert가 가장 길지만, 컴파일로 호출 오버헤드를 걷어 내면 Vision Encoder가 병목이 되고, 그때는 정밀도가 효과를 냅니다.</p></div>
    <div class="card"><figure class="chart" id="chart-stage"></figure></div>
    <div class="card" id="stage-table"></div>
  </section>

  <section aria-labelledby="s-effects">
    <div class="section-head"><h2 id="s-effects">설정 항목별 효과</h2>
      <p class="muted">다른 항목이 모두 같은 설정 쌍끼리 비교한 값입니다. 범위가 넓은 항목은 다른 설정에 따라 효과가 크게 달라진다는 뜻입니다. 그래서 한 번에 하나씩 바꿔 보는 방식은 목표를 충족하는 설정에 닿기까지 실측이 더 듭니다(아래 탐색 효율). 다만 최대 횟수 안에는 그 방식도 최적 설정에 도달했습니다.</p></div>
    <div class="card" id="effects"></div>
  </section>

  <section aria-labelledby="s-pred">
    <div class="section-head"><h2 id="s-pred">예측 정확도</h2>
      <p class="muted">무작위로 고른 설정 N개의 실측값만으로 예측기를 학습하고, 나머지 설정 전체의 실측값과 비교했습니다. 지연을 단계별로 예측해 합치는 방식이, 지연을 한 덩어리로 예측하는 방식보다 적은 데이터에서 더 정확합니다.</p></div>
    <div class="card"><figure class="chart" id="chart-curve"></figure></div>
    <div class="card" id="curve-table"></div>
    <p class="note" id="noise-note"></p>
  </section>

  <section aria-labelledby="s-search">
    <div class="section-head"><h2 id="s-search">탐색 효율</h2>
      <p class="muted">배포 목표(제어 주기에서 나온 지연 한도, 메모리 한도, 출력 편차 한도)마다, 목표를 충족하는 설정을 처음 실측할 때까지 몇 번을 재야 하는지 세 가지 방식으로 비교했습니다. 세 방식 모두 기준 설정 측정에서 출발하고, 정답표에서 실측값을 조회하므로 조건이 같습니다.</p></div>
    <div class="card"><figure class="chart" id="chart-search"></figure></div>
    <div class="card" id="search-table"></div>
    <p class="note">큰 숫자는 실측 횟수의 중앙값, 그 아래는 사분위 범위 · 최대 횟수 안에 찾은 비율(성공)입니다. 「하나씩 바꿔 보기」는 기준 설정에서 항목을 하나씩 바꿔 가며 가장 나은 값을 고정해 가는, 사람이 손으로 튜닝하는 순서를 흉내 낸 방식입니다.</p>
    <h3>첫 충족까지 걸린 시간</h3>
    <div class="card" id="time-table"></div>
    <p class="note">목표를 충족하는 설정을 처음 찾을 때까지 컴퓨터가 쓴 시간의 중앙값(초)입니다. 설정을 처음 적용할 때의 준비·컴파일 시간과 측정 시간을 실측 기록대로 더했습니다. 「캐시 없음」은 컴파일된 코드가 디스크에 없어 새 설정마다 컴파일하는 경우(그 모델을 처음 튜닝할 때)이고, 「캐시 있음」은 이미 컴파일된 코드가 남아 있는 경우(같은 모델을 다시 튜닝할 때)입니다. 찾은 실행만으로 계산했으므로 성공률이 낮은 방식의 시간은 실제보다 짧게 보입니다.</p>
    <div class="card"><figure class="chart" id="chart-anytime"></figure></div>
    <div id="ablation-block" style="display:flex;flex-direction:column;gap:14px">
      <h3>구성 요소의 영향</h3>
      <p class="muted">RoboTune에서 한 가지만 바꿨을 때의 결과입니다. 예측기가 지연을 단계별로 나누지 않게 하거나, 추천할 때 시도 비용(컴파일 여부)을 보지 않게 했습니다. 칸은 실측 횟수 중앙값(사분위) · 성공률 · 캐시 없을 때의 시간입니다.</p>
      <div class="card" id="ablation"></div>
    </div>
    <p class="note" id="cost-note"></p>
  </section>

  <section aria-labelledby="s-trace">
    <div class="section-head"><h2 id="s-trace">튜닝 한 번의 기록</h2><h3 id="trace-title"></h3><p class="muted" id="trace-sub"></p></div>
    <div class="card" id="trace"></div>
  </section>

  <section aria-labelledby="s-limits">
    <h2 id="s-limits">이 결과가 말하지 않는 것</h2>
    <div class="card">
      <ul style="margin:0;padding-left:18px;display:flex;flex-direction:column;gap:6px;max-width:80ch">
        <li>장치는 개발용 GPU 한 대, 모델은 SmolVLA 한 종입니다. Jetson Orin·Thor 같은 온보드 장치와 더 큰 VLA에서는 병목과 수치가 달라지며, 이번 결과로 그 값을 추정할 수 없습니다.</li>
        <li>출력 편차는 기준 출력과의 차이일 뿐 작업 성공률이 아닙니다. 편차가 작으면 성공률이 유지될 가능성이 높지만, 시뮬레이터나 실제 로봇에서의 성공률 검증은 하지 않았습니다.</li>
        <li>탐색 비교는 미리 전수 측정한 정답표를 조회하는 방식이어서, 측정 잡음이 매번 새로 생기는 실제 사용 상황보다 조건이 깨끗합니다.</li>
        <li>외부 엔지니어가 이 도구를 써서 실제로 시간을 줄였는지는 아직 확인하지 않았습니다. 여기 있는 것은 측정 횟수와 탐색 소요 시간(컴퓨터가 설정 적용·컴파일·측정에 쓴 시간)의 비교입니다.</li>
      </ul>
    </div>
  </section>

  <footer><span>RoboTune MVP · 실측 데이터와 코드는 저장소의 data/, src/robotune/ 에 있습니다.</span></footer>
</div>
"""


def build_html(data: dict[str, Any], fragment: bool = False) -> str:
    """The report page. `fragment=True` omits the document shell (for hosts that wrap the page)."""
    css = (STATIC / "app.css").read_text()
    charts = (STATIC / "charts.js").read_text()
    script = (STATIC / "report.js").read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    inner = (
        f"<title>RoboTune MVP 결과</title>\n<style>\n{css}\n</style>\n{BODY}\n"
        f"<script>window.RT_DATA = {payload};</script>\n<script>\n{charts}\n</script>\n<script>\n{script}\n</script>\n"
    )
    if fragment:
        return inner
    return f'<!doctype html>\n<html lang="ko">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n</head>\n<body>\n{inner}</body>\n</html>\n'


# ---------------------------------------------------------------------------------------------- PNG figures
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894")
CONTEXT = ("#8d96a3", "#c3c9d1")


def _setup_matplotlib():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("ROBOTUNE_WORK_DIR", ".work")) / "mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    korean = False
    font = os.environ.get("ROBOTUNE_FONT")
    if font and Path(font).is_file():
        fm.fontManager.addfont(font)
        bold = Path(font.replace("Regular", "Bold"))
        if bold != Path(font) and bold.is_file():
            fm.fontManager.addfont(str(bold))
        plt.rcParams["font.family"] = fm.FontProperties(fname=font).get_name()
        korean = True
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "figure.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )
    return plt, korean


def write_figures(data: dict[str, Any], out_dir: str) -> list[str]:
    """PNG versions of the main charts for pasting into the written report."""
    plt, ko = _setup_matplotlib()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = (lambda k, e: k) if ko else (lambda k, e: e)
    written: list[str] = []
    stage_names = {"vision": "Vision Encoder", "prefill": "LLM Prefill", "action": "Action Expert", "decode": "LLM Decode"}

    # 1) stage breakdown (stacked horizontal bars, 2 px white gaps, total at the tip)
    rows = data["stage_rows"]
    en_labels = ["Default config", "Precision only (BF16)", "Compile only (CUDA Graph)", "Best, deviation ≤ 0.005", "Best, deviation ≤ 0.03"]
    fig, ax = plt.subplots(figsize=(7.2, 0.52 * len(rows) + 1.1))
    stages = [s["id"] for s in data["stages"]]
    xmax = max(sum(r["values"].values()) for r in rows)
    for i, r in enumerate(rows):
        left = 0.0
        for j, s in enumerate(stages):
            v = r["values"][s]
            ax.barh(i, v, left=left, height=0.42, color=SERIES[j], edgecolor="white", linewidth=1.6, label=stage_names.get(s, s) if i == 0 else None)
            if v > xmax * 0.06:
                ax.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            left += v
        ax.text(left + xmax * 0.012, i, f"{left:.1f} ms", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['label']}\n{r['sub']}" if r["sub"] else r["label"] for r in rows] if ko else en_labels[: len(rows)])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.14)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(t("추론 1회의 단계별 시간, 중앙값 (ms)", "Stage time per inference, median (ms)"))
    ax.legend(loc="lower right", ncol=3, fontsize=8, bbox_to_anchor=(1.0, 1.0))
    written.append(_save(fig, plt, out / "fig1_stage_breakdown.png"))

    # 2) predictor learning curve (emphasis: shipped model in blue, ablation in grey; direct end labels)
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for key, color, label, weight in (("monolithic", CONTEXT[0], t("단계 구분 없는 예측기", "single latency model"), "normal"), ("stage-wise", SERIES[0], t("단계별 예측기 (RoboTune)", "stage-wise model (RoboTune)"), "bold")):
        pts = data["curve"].get(key) or []
        if not pts:
            continue
        xs, ys = [p["n_train"] for p in pts], [p["latency_mape"] for p in pts]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5.5, markeredgecolor="white", markeredgewidth=1.4, label=label)
        ax.annotate(f"{ys[-1]:.1f} %  {label}", (xs[-1], ys[-1]), xytext=(8, 0 if key == "stage-wise" else 6), textcoords="offset points", va="center", fontsize=8, fontweight=weight)
    ax.set_xscale("log", base=2)
    ticks = [n for n in (8, 16, 32, 64, 128, 256) if any(p["n_train"] == n for p in data["curve"].get("stage-wise", []))]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(n) for n in ticks])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(t("학습에 쓴 실측 설정 수", "measured configs used for training"))
    ax.set_title(t("지연 예측 오차 (%), 학습에 쓰지 않은 설정에서 평가", "Latency prediction error (%), on held-out configs"), loc="left")
    ax.margins(x=0.32)
    ax.set_xlim(left=min(ticks) * 0.85 if ticks else None)
    written.append(_save(fig, plt, out / "fig2_prediction_error.png"))

    # 3) search efficiency (grouped thin bars per scenario)
    bench = data["bench"]
    budget = data["meta"]["budget"]
    strategies = (("robotune", SERIES[0], "RoboTune"), ("ofat", CONTEXT[0], t("하나씩 바꿔 보기", "one factor at a time")), ("random", CONTEXT[1], t("무작위 탐색", "random search")))
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(bench) + 1.2))
    h = 0.24
    for i, b in enumerate(bench):
        for j, (key, color, label) in enumerate(strategies):
            st = b["strategies"].get(key)
            if not st:
                continue
            raw = st["trials_median"]
            v = min(raw, budget)
            y = i + (j - 1) * (h + 0.03)
            ax.barh(y, v, height=h, color=color, label=label if i == 0 else None)
            ax.text(v + budget * 0.012, y, (f"> {budget}" if raw > budget else _count(raw)), va="center", fontsize=8, fontweight="bold" if key == "robotune" else "normal")
    ax.set_yticks(range(len(bench)))
    ax.set_yticklabels([f"{b['scenario']}  {b['label']}" if ko else f"{b['scenario']} ({b['frac_feasible'] * 100:.1f} % feasible)" for b in bench])
    ax.invert_yaxis()
    ax.set_xlim(0, budget * 1.1)
    ax.set_xticks(list(range(0, budget + 1, max(5, budget // 4))))
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(t(f"목표 충족 설정을 처음 찾기까지의 실측 횟수, 중앙값 (최대 {budget}회)", f"measurements until the first goal-meeting config, median (budget {budget})"))
    ax.legend(loc="lower right", ncol=3, fontsize=8, bbox_to_anchor=(1.0, 1.0))
    written.append(_save(fig, plt, out / "fig3_search_efficiency.png"))

    # 4) one tuning run: measured value of every trial and the best goal-meeting one so far
    trace = next((x for x in data["traces"] if x["scenario"] == data["focus"]), data["traces"][0] if data["traces"] else None)
    if trace:
        hist = trace["history"]
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        xs = [r["trial"] for r in hist]
        ax.scatter([r["trial"] for r in hist if not r["feasible"]], [r["e2e_p95"] for r in hist if not r["feasible"]], s=34, facecolors="white", edgecolors=CONTEXT[0], linewidths=1.5, label=t("목표 미충족", "misses the goal"), zorder=3)
        ax.scatter([r["trial"] for r in hist if r["feasible"]], [r["e2e_p95"] for r in hist if r["feasible"]], s=38, color=SERIES[0], edgecolors="white", linewidths=1.2, label=t("목표 충족", "meets the goal"), zorder=4)
        limit = trace["goal"].get("latency")
        if limit:
            ax.axhline(limit, color=AXIS, linewidth=1)
            ax.text(xs[-1] + 0.4, limit, t(f"한도 {limit:g} ms", f"limit {limit:g} ms"), va="center", fontsize=8, fontweight="bold")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(t("실측 순서", "measurement #"))
        ax.set_title(t(f"{trace['scenario']} 튜닝 기록: 실측 p95 지연 (ms, 로그 축)", f"{trace['scenario']} tuning run: measured p95 latency (ms, log axis)"), loc="left")
        ax.legend(loc="upper right", fontsize=8)
        ax.margins(x=0.12)
        from matplotlib.ticker import ScalarFormatter

        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(ScalarFormatter())
        ax.tick_params(axis="y", which="minor", labelsize=7.5)
        written.append(_save(fig, plt, out / "fig4_tuning_run.png"))
    return written


def _save(fig, plt, path: Path) -> str:
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def write_markdown(data: dict[str, Any], path: str) -> str:
    """The same numbers as the HTML report, as Markdown tables (for the README and written reports)."""
    S, budget = data["summary"], data["meta"]["budget"]
    knobs = {k["name"]: k for k in S["space"]}

    def vl(name: str, value: Any) -> str:
        return knobs[name]["value_labels"].get(str(value), str(value))

    def changed(cfg: dict[str, Any]) -> str:
        diff = [vl(n, cfg[n]) for n in knobs if str(cfg[n]) != str(knobs[n]["default"])]
        return ", ".join(diff) or "(기준 설정)"

    lines = [f"# RoboTune MVP 실측 결과 ({S['generated']})", ""]
    lines += [f"- 모델: `{S['model'].get('model_id')}` ({S['model'].get('params_m', 0):.0f} M 파라미터), 입력: {S['model'].get('workload', '-')}"]
    lines += [f"- 장치: {S['hardware'].get('gpu')} / PyTorch {S['software'].get('torch')} / LeRobot {S['software'].get('lerobot')}"]
    lines += [f"- 설정 공간 {S['space_size']}개 전부 실측 (실패 {S['n_failed']}개, 불안정 판정 {S['n_unstable']}개)", ""]

    lines += ["## 기준점", "", "| 설정 | p95 지연 (ms) | 메모리 (GB) | 출력 편차 (RMSE) | 기준과 다른 항목 |", "|---|---:|---:|---:|---|"]
    if S.get("stock"):
        lines.append(f"| LeRobot 원본 호출 (`sample_actions`) | {S['stock']['e2e_p95']:.1f} | - | - | 라이브러리 그대로 |")
    for label, row in (("RoboTune 기준 설정", S["default"]), ("FP32 기준(출력 편차의 기준)", S["reference"]), ("최선, 편차 ≤ 0.005", S["fastest_lossless"]), ("전체 최소 지연 (편차 무시)", S["fastest"])):
        if row:
            lines.append(f"| {label} | {row['e2e_p95']:.1f} | {row['mem_gb']:.2f} | {row['rmse']:.4f} | {changed(row)} |")
    lines.append("")

    lines += ["## 단계별 지연 (중앙값, ms)", "", "| 설정 | " + " | ".join(s["label"] for s in data["stages"]) + " | p95 지연 | 메모리 (GB) | 출력 편차 |", "|---|" + "---:|" * (len(data["stages"]) + 3)]
    for r in data["stage_rows"]:
        lines.append(f"| {r['label']}{' — ' + r['sub'] if r['sub'] else ''} | " + " | ".join(f"{r['values'][s['id']]:.1f}" for s in data["stages"]) + f" | {r['e2e_p95']:.1f} | {r['mem_gb']:.2f} | {r['rmse']:.4f} |")
    lines.append("")

    lines += ["## 설정 항목별 효과 (다른 항목이 같은 쌍끼리 비교)", "", "| 항목 | 기준값 → 바꾼 값 | p95 지연 배율 (중앙값) | 범위 | 메모리 배율 | 출력 편차 변화 |", "|---|---|---:|---:|---:|---:|"]
    for e in S["knob_effects"]:
        lines.append(f"| {e['label']} | {vl(e['knob'], e['default'])} → {e['value_label']} | ×{e['latency_ratio_median']:.2f} | ×{e['latency_ratio_min']:.2f} – ×{e['latency_ratio_max']:.2f} | ×{e['memory_ratio_median']:.2f} | {e['rmse_delta_median']:+.4f} |")
    lines.append("")

    lines += ["## 예측 정확도 (학습에 쓰지 않은 설정에서 평가)", "", "| 실측 설정 수 | 지연 오차 %, 단계별 예측기 | 지연 오차 %, 단계 구분 없는 예측기 | 메모리 오차 % | 출력 편차 오차 (log10) | 지연 순위 상관 |", "|---:|---:|---:|---:|---:|---:|"]
    mono = {r["n_train"]: r for r in data["curve"].get("monolithic", [])}
    for r in data["curve"].get("stage-wise", []):
        m = mono.get(r["n_train"])
        lines.append(f"| {r['n_train']} | {r['latency_mape']:.1f} | {m['latency_mape']:.1f} |" if m else f"| {r['n_train']} | {r['latency_mape']:.1f} | - |")
        lines[-1] += f" {r['memory_mape']:.1f} | {r['quality_log10_mae']:.2f} | {r['latency_spearman']:.3f} |"
    if S.get("noise"):
        lines += ["", f"측정 재현성: {S['noise']['n_configs']}개 설정을 다른 프로세스에서 다시 쟀을 때 p95 지연 차이의 중앙값 {S['noise']['latency_spread_median_pct']:.1f} %, 최대 {S['noise']['latency_spread_max_pct']:.1f} %."]
    lines.append("")

    def cell(st: dict[str, Any] | None) -> str:
        if not st:
            return "-"
        med = f"{budget} 초과" if st["trials_median"] > budget else _count(st["trials_median"])
        return f"{med} (성공 {st['success_rate'] * 100:.0f} %)"

    def secs(st: dict[str, Any] | None, key: str) -> str:
        v = (st or {}).get(key)
        return "-" if v is None or v != v else f"{v:.0f}"

    lines += [f"## 탐색 효율: 목표 충족 설정을 처음 찾기까지의 실측 횟수 (중앙값, 시드 {data['meta']['seeds']}개, 최대 {budget}회)", "", "| 시나리오 | 충족 설정 | RoboTune | 하나씩 바꿔 보기 | 무작위 탐색 |", "|---|---:|---:|---:|---:|"]
    for b in data["bench"]:
        st = b["strategies"]
        lines.append(f"| {b['scenario']} {b['label']} | {b['n_feasible']}개 ({b['frac_feasible'] * 100:.1f} %) | {cell(st.get('robotune'))} | {cell(st.get('ofat'))} | {cell(st.get('random'))} |")
    lines += ["", "## 첫 충족까지 걸린 시간 (중앙값, 초)", "", "| 시나리오 | RoboTune, 캐시 없음 | 하나씩 바꿔 보기, 캐시 없음 | RoboTune, 캐시 있음 | 하나씩 바꿔 보기, 캐시 있음 |", "|---|---:|---:|---:|---:|"]
    for b in data["bench"]:
        st = b["strategies"]
        lines.append(f"| {b['scenario']} {b['label']} | {secs(st.get('robotune'), 'cost_median_s')} | {secs(st.get('ofat'), 'cost_median_s')} | {secs(st.get('robotune'), 'cost_median_warm_s')} | {secs(st.get('ofat'), 'cost_median_warm_s')} |")
    if data.get("pooled"):
        pl = data["pooled"]
        lines.append(f"| 전체 실행 | {secs(pl.get('robotune'), 'cost_median_s')} | {secs(pl.get('ofat'), 'cost_median_s')} | {secs(pl.get('robotune'), 'cost_median_warm_s')} | {secs(pl.get('ofat'), 'cost_median_warm_s')} |")
    lines += ["", "설정을 처음 적용할 때의 준비·컴파일 시간과 측정 시간을 실측 기록대로 더한 값이다. 「캐시 없음」은 새 설정마다 컴파일하는 경우(그 모델을 처음 튜닝할 때), 「캐시 있음」은 컴파일된 코드가 디스크에 남아 있는 경우(같은 모델을 다시 튜닝할 때)다. 찾은 실행만으로 계산했으므로 성공률이 낮은 방식의 시간은 실제보다 짧게 보인다."]
    if data.get("pooled"):
        names = (("robotune", "RoboTune"), ("ofat", "하나씩 바꿔 보기"), ("random", "무작위 탐색"))
        lines += ["", f"시나리오 {len(data['bench'])}개 × 시드 {data['meta']['seeds']}개를 합친 전체 실행 기준:", "", "| 방식 | 실측 횟수 중앙값 | 10회 안에 찾은 비율 | 최대 횟수 안에 찾은 비율 | 가장 오래 걸린 실행 |", "|---|---:|---:|---:|---:|"]
        for key, name in names:
            pl = data["pooled"].get(key)
            if not pl:
                continue
            med = f"{budget} 초과" if pl["trials_median"] > budget else _count(pl["trials_median"])
            worst = f"{budget}회 안에 못 찾음" if pl["trials_max"] > budget else f"{_count(pl['trials_max'])}회"
            lines.append(f"| {name} | {med} | {pl['within_10'] * 100:.0f} % | {pl['success_rate'] * 100:.0f} % | {worst} |")
    if data.get("ablation"):
        lines += ["", "구성 요소의 영향 (RoboTune에서 한 가지만 바꾼 비교. 시간은 캐시 없을 때의 중앙값):", "", "| 시나리오 | RoboTune | 단계 구분 없는 예측기 | 비용을 보지 않는 추천 |", "|---|---:|---:|---:|"]
        for a in data["ablation"]:
            lines.append(" | ".join([f"| {a['label']}"] + [cell(a.get(k)).replace(")", f", {secs(a.get(k), 'cost_median_s')}초)") for k in ("stage", "mono", "nocost")]) + " |")
    ex = S["exhaustive_cost_s"]
    lines += ["", f"전수 측정 비용: 측정 {ex['measure'] / 60:.0f}분 + 설정 적용·컴파일 {ex['setup_cold'] / 60:.0f}분 = 약 {ex['total'] / 60:.0f}분.", ""]
    Path(path).write_text("\n".join(lines))
    return path


def write_report(data_dir: str, results_dir: str, out_html: str | None = None, figures: bool = True, focus: str = FOCUS_DEFAULT) -> dict[str, Any]:
    data = report_data(data_dir, results_dir, focus)
    out_html = out_html or str(Path(results_dir) / "report.html")
    Path(out_html).write_text(build_html(data))
    figs = write_figures(data, str(Path(results_dir) / "figures")) if figures else []
    md = write_markdown(data, str(Path(results_dir) / "RESULTS.md"))
    return {"html": out_html, "figures": figs, "markdown": md, "data": data}
