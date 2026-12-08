/* Static results report: renders window.RT_DATA (written by `robotune report`). */
(function () {
  "use strict";
  const D = window.RT_DATA, C = window.RTCharts, fmt = C.fmtNum;
  const $ = (id) => document.getElementById(id);
  function h(tag, cls, text, parent) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  const S = D.summary, space = S.space;
  const knob = (name) => space.find((k) => k.name === name);
  const vlabel = (name, v) => { const k = knob(name); return k && k.value_labels[String(v)] ? k.value_labels[String(v)] : String(v); };
  function chips(cfg, parent) {
    const box = h("div", "knobs", null, parent);
    for (const k of space) {
      const changed = String(cfg[k.name]) !== String(k.default);
      const c = h("span", "knob" + (changed ? " changed" : ""), vlabel(k.name, cfg[k.name]), box);
      c.title = `${k.label}: ${vlabel(k.name, cfg[k.name])}`;
    }
  }
  function table(parent, columns, rows, leftCols) {
    const wrap = h("div", "table-wrap", null, parent);
    const t = h("table", null, null, wrap);
    const tr = h("tr", null, null, h("thead", null, null, t));
    columns.forEach((c, i) => { const th = h("th", null, c, tr); if ((leftCols || [0]).includes(i)) th.style.textAlign = "left"; });
    const tb = h("tbody", null, null, t);
    rows.forEach((r) => {
      const row = h("tr", null, null, tb);
      r.forEach((c, i) => {
        const td = h("td", (leftCols || [0]).includes(i) ? "left" : "", null, row);
        if (c instanceof Node) td.appendChild(c); else td.textContent = c;
      });
    });
    return t;
  }
  function tile(parent, label, value, unit, delta, good) {
    const t = h("div", "tile", null, parent);
    h("div", "label", label, t);
    const v = h("div", "value", value, t);
    if (unit) h("span", "u", unit, v);
    if (delta) h("div", "delta" + (good ? " good" : ""), delta, t);
  }
  const STRAT = [
    { key: "robotune", label: D.labels.robotune, short: "RoboTune", color: "var(--series-1)", emphasis: true },
    { key: "ofat", label: D.labels.ofat, short: "하나씩 바꾸기", color: "var(--context-1)" },
    { key: "random", label: D.labels.random, short: "무작위", color: "var(--context-2)" },
  ];

  /* ---- header ---- */
  const meta = $("meta");
  const chip = (label, value) => { const c = h("span", "chip", null, meta); c.append(label + " "); h("strong", null, value, c); };
  chip("모델", `${S.model.model_id} (${fmt(S.model.params_m, 0)} M 파라미터)`);
  chip("목표 GPU", S.hardware.gpu);
  chip("실측 설정", `${S.n_measured.toLocaleString("ko-KR")}개 전부`);
  chip("작성", S.generated);

  /* ---- headline tiles ---- */
  const best = S.fastest_lossless, base = S.default;
  const tiles = $("tiles");
  const stockP95 = S.stock ? S.stock.e2e_p95 : null;
  tile(tiles, "LeRobot 원본 호출 p95 지연", stockP95 ? fmt(stockP95) : "–", "ms", `같은 연산의 RoboTune 기준 설정 ${fmt(base.e2e_p95)} ms`);
  tile(tiles, "출력을 유지한 최선 설정", fmt(best.e2e_p95), "ms", `원본 대비 ${fmt((stockP95 || base.e2e_p95) / best.e2e_p95, 1)}배 빠름 · 편차 ${fmt(best.rmse, 4)}`, true);
  const c16 = (D.curve["stage-wise"] || []).find((r) => r.n_train === 16), c32 = (D.curve["stage-wise"] || []).find((r) => r.n_train === 32);
  tile(tiles, "실측 16개로 학습한 지연 예측 오차", c16 ? fmt(c16.latency_mape, 1) : "–", "%", c32 ? `32개면 ${fmt(c32.latency_mape, 1)} % (나머지 설정 전체에서 평가)` : "");
  // Counts of measurements: medians over an even number of runs can be x.5, so never round them away.
  const cnt = (v) => v === null || v === undefined ? "–" : Number.isInteger(v) ? fmt(v, 0) : fmt(v, 1);
  const pooled = (key) => (D.pooled && D.pooled[key] ? D.pooled[key].trials_median : null);
  const over = (v) => v !== null && v > D.meta.budget ? `${D.meta.budget}회 초과` : `${cnt(v)}회`;
  tile(tiles, "목표 충족 설정을 찾기까지 실측 횟수", cnt(pooled("robotune")), "회", `수작업 방식 ${over(pooled("ofat"))} · 무작위 ${over(pooled("random"))} (시나리오 ${D.bench.length}개 × 시드 ${D.meta.seeds}개 전체의 중앙값)`, true);

  /* ---- what was measured ---- */
  const setup = $("setup");
  const p = S.protocol || {};
  const rowsSetup = [
    ["모델", `${S.model.model_id} — ${S.model.family || "VLA"}; Vision ${fmt(S.model.vision_params_m, 0)} M · LLM ${fmt(S.model.llm_params_m, 0)} M · Action Expert ${fmt(S.model.expert_params_m, 0)} M`],
    ["입력", `${S.model.workload || "–"}; action chunk ${S.model.chunk_size || "–"} × ${S.model.action_dim || "–"}차원`],
    ["장치", `${S.hardware.gpu || "–"} (${fmt(S.hardware.gpu_mem_gb, 0)} GB) · ${S.hardware.cpu || "–"} · PyTorch ${S.software.torch || "–"} · LeRobot ${S.software.lerobot || "–"}`],
    ["측정", `설정마다 워밍업 뒤 end-to-end ${p.n_e2e || 30}회(끝에서 한 번만 동기화)와 단계별 ${p.n_staged || 10}회(단계마다 동기화). 연속한 두 구간의 중앙값이 ${fmt((p.stability_tol || 0.03) * 100, 0)} % 안에서 일치할 때까지 다시 잽니다.`],
    ["출력 편차", "실제 LIBERO 관측 8개와 고정된 초기 노이즈에서, FP32 기준 설정이 낸 action chunk와의 RMSE(정규화 action 단위). 같은 설정에서 노이즈만 바꾸면 약 0.07 달라지므로, 그보다 충분히 작으면 정책의 자체 흔들림 안쪽입니다."],
  ];
  table(setup, ["항목", "내용"], rowsSetup, [0, 1]).querySelectorAll("td").forEach((td) => { td.style.whiteSpace = "normal"; });
  const knobRows = space.map((k) => [k.label, k.values.map((v) => vlabel(k.name, v) + (String(v) === String(k.default) ? " (기준)" : "")).join(" · "), k.help]);
  const kt = table($("knobs"), ["설정 항목", "값", "설명"], knobRows, [0, 1, 2]);
  kt.querySelectorAll("td").forEach((td) => { td.style.whiteSpace = "normal"; });

  /* ---- stage breakdown ---- */
  const colors = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];
  const stageSeries = D.stages.map((s, i) => ({ key: s.id, label: s.label, color: colors[i] }));
  C.stackedBars($("chart-stage"), {
    title: "추론 1회의 단계별 시간", subtitle: "단계 사이마다 GPU를 동기화해 잰 중앙값 (ms)", unit: "ms", series: stageSeries,
    rows: D.stage_rows.map((r) => ({ label: r.label, sub: r.sub, values: r.values })),
  });
  table($("stage-table"), ["설정", "달라진 항목", "p95 지연 (ms)", "메모리 (GB)", "출력 편차"], D.stage_rows.map((r) => { const box = document.createElement("div"); chips(r.config, box); return [r.label, box.firstChild, fmt(r.e2e_p95), fmt(r.mem_gb, 2), fmt(r.rmse, 4)]; }), [0, 1]);

  /* ---- knob effects ---- */
  table($("effects"), ["설정 항목", "기준값 → 바꾼 값", "p95 지연 배율 (중앙값)", "범위", "메모리 배율", "출력 편차 변화"], S.knob_effects.map((e) => [e.label, `${vlabel(e.knob, e.default)} → ${e.value_label}`, `×${fmt(e.latency_ratio_median, 2)}`, `×${fmt(e.latency_ratio_min, 2)} – ×${fmt(e.latency_ratio_max, 2)}`, `×${fmt(e.memory_ratio_median, 2)}`, `${e.rmse_delta_median >= 0 ? "+" : ""}${fmt(e.rmse_delta_median, 4)}`]), [0, 1]);

  /* ---- predictor accuracy ---- */
  const variants = [
    { key: "stage-wise", label: "단계별 예측기 (RoboTune)", short: "단계별", color: "var(--series-1)", emphasis: true },
    { key: "monolithic", label: "단계 구분 없는 예측기", short: "단일", color: "var(--context-1)" },
  ];
  C.line($("chart-curve"), {
    title: "실측 설정 수에 따른 지연 예측 오차", subtitle: "학습에 쓰지 않은 나머지 설정 전체에서 잰 평균 절대 백분율 오차 (%)",
    series: variants.map((v) => ({ ...v, points: (D.curve[v.key] || []).map((r) => ({ x: r.n_train, y: r.latency_mape })) })),
    xLabel: "학습에 쓴 실측 설정 수", unit: "%", yMin: 0, logX: true, xTicks: (D.curve["stage-wise"] || []).map((r) => r.n_train).filter((n) => [8, 16, 32, 64, 128, 256].includes(n)),
    yFmt: (v) => fmt(v, 1),
  });
  table($("curve-table"), ["실측 설정 수", "지연 오차 (%)", "지연 오차 90백분위 (%)", "메모리 오차 (%)", "출력 편차 오차 (log10)", "지연 순위 상관", "80 % 구간 적중률"],
    (D.curve["stage-wise"] || []).filter((r) => [8, 16, 32, 64, 128, 256].includes(r.n_train)).map((r) => [String(r.n_train), fmt(r.latency_mape, 1), fmt(r.latency_p90ape, 1), fmt(r.memory_mape, 1), fmt(r.quality_log10_mae, 2), fmt(r.latency_spearman, 3), `${fmt(r.latency_cover80 * 100, 0)} %`]));

  /* ---- search efficiency ---- */
  const budget = D.meta.budget;
  C.groupedBars($("chart-search"), {
    title: "목표를 충족하는 첫 설정을 찾기까지의 실측 횟수", subtitle: `시나리오별 중앙값 (무작위 시드 ${D.meta.seeds}개, 최대 ${budget}회). 짧을수록 좋습니다.`, unit: "회", intTicks: true,
    series: STRAT, fmt: cnt,
    groups: D.bench.map((b) => ({
      label: `${b.scenario} ${b.label}`, sub: `충족 설정 ${b.n_feasible}개 (${fmt(b.frac_feasible * 100, 1)} %)`,
      values: Object.fromEntries(STRAT.map((s) => [s.key, b.strategies[s.key] ? Math.min(b.strategies[s.key].trials_median, budget) : null])),
      capped: Object.fromEntries(STRAT.map((s) => [s.key, b.strategies[s.key] ? b.strategies[s.key].trials_median > budget : false])),
      notes: Object.fromEntries(STRAT.map((s) => [s.key, b.strategies[s.key] ? `${budget}회 안에 찾은 비율 ${fmt(b.strategies[s.key].success_rate * 100, 0)} %` : ""])),
    })),
  });
  const trials = (st) => !st ? "–" : st.trials_median > budget ? `${budget} 초과` : cnt(st.trials_median);
  const iqr = (st) => !st || st.trials_p25 > budget ? "" : `${fmt(st.trials_p25, 0)}–${st.trials_p75 > budget ? budget + " 초과" : fmt(st.trials_p75, 0)}`;
  const pct = (st) => st ? `${fmt(st.success_rate * 100, 0)} %` : "–";
  const cell = (st) => `${trials(st)}${iqr(st) ? " (" + iqr(st) + ")" : ""}`;
  function searchCell(st) {
    const box = document.createElement("div");
    h("span", null, `${trials(st)}${st && st.trials_median > budget ? "" : "회"}`, box);
    if (st) h("span", "sub", [iqr(st) ? `사분위 ${iqr(st)}` : "", `성공 ${pct(st)}`].filter(Boolean).join(" · "), box);
    return box;
  }
  table($("search-table"), ["시나리오", "충족 설정", "RoboTune", "하나씩 바꿔 보기", "무작위 탐색"],
    D.bench.map((b) => [`${b.scenario} ${b.label}`, `${b.n_feasible}개 (${fmt(b.frac_feasible * 100, 1)} %)`, searchCell(b.strategies.robotune), searchCell(b.strategies.ofat), searchCell(b.strategies.random)]));

  /* share of runs that have found a goal-meeting config after k measurements, all scenarios pooled */
  C.line($("chart-anytime"), {
    title: "실측 횟수별 목표 달성률", subtitle: `시나리오 ${D.bench.length}개 × 시드 ${D.meta.seeds}개 전체에서, 그 횟수 안에 목표 충족 설정을 찾은 실행의 비율 (%)`,
    series: STRAT.map((s) => ({ ...s, points: (D.success[s.key] || []).map((y, i) => ({ x: i + 1, y: y * 100 })) })),
    xLabel: "실측 횟수", unit: "%", yMin: 0, intX: true, markers: false, yFmt: (v) => fmt(v, 0),
  });
  const secs = (st, key) => { const v = st ? st[key] : null; return v === null || v === undefined || !isFinite(v) ? "–" : `${fmt(v, 0)}초`; };
  const timeRows = D.bench.map((b) => [`${b.scenario} ${b.label}`, secs(b.strategies.robotune, "cost_median_s"), secs(b.strategies.ofat, "cost_median_s"), secs(b.strategies.robotune, "cost_median_warm_s"), secs(b.strategies.ofat, "cost_median_warm_s")]);
  if (D.pooled) timeRows.push(["전체 실행", secs(D.pooled.robotune, "cost_median_s"), secs(D.pooled.ofat, "cost_median_s"), secs(D.pooled.robotune, "cost_median_warm_s"), secs(D.pooled.ofat, "cost_median_warm_s")]);
  table($("time-table"), ["시나리오", "RoboTune, 캐시 없음", "하나씩 바꿔 보기, 캐시 없음", "RoboTune, 캐시 있음", "하나씩 바꿔 보기, 캐시 있음"], timeRows);
  if (D.ablation && D.ablation.length) {
    const abl = (st) => !st ? "–" : `${cell(st)} · ${pct(st)} · ${secs(st, "cost_median_s")}`;
    table($("ablation"), ["시나리오", "RoboTune", "단계 구분 없는 예측기", "비용을 보지 않는 추천"], D.ablation.map((a) => [a.label, abl(a.stage), abl(a.mono), abl(a.nocost)]));
  } else { $("ablation-block").hidden = true; }

  /* ---- example trace ---- */
  const tr = D.traces.find((t) => t.scenario === D.focus) || D.traces[0];
  if (tr) {
    $("trace-title").textContent = `${tr.scenario} (${tr.label}) 튜닝 기록`;
    $("trace-sub").textContent = `${tr.first_feasible_at ? tr.first_feasible_at + "번째 측정에서 처음 목표를 충족했고, " : "목표를 충족하지 못했고, "}총 ${tr.n_trials}회 측정에 실측 당시 기준 ${fmt(tr.cost_s / 60, 1)}분이 걸렸습니다. 예측값은 그 설정을 측정하기 전에 모델이 낸 값입니다.`;
    const names = { latency: "지연", memory: "메모리", quality: "편차" };
    table($("trace"), ["#", "설정", "예측 p95 (ms)", "실측 p95 (ms)", "메모리 (GB)", "출력 편차", "판정"], tr.history.map((r) => {
      const box = document.createElement("div"); chips(r.config, box);
      const pill = document.createElement("span");
      if (r.feasible) { pill.className = "pill ok"; pill.textContent = "목표 충족"; }
      else { pill.className = "pill bad"; const over = Object.keys(r.violations).filter((k) => r.violations[k]).map((k) => names[k]); pill.textContent = over.length ? `${over.join("·")} 초과` : "미충족"; }
      return [String(r.trial), box.firstChild, r.pred ? fmt(r.pred.e2e_p95) : "–", fmt(r.e2e_p95), fmt(r.mem_gb, 2), fmt(r.rmse, 4), pill];
    }), [1]);
  }

  /* ---- cost & noise footnotes ---- */
  const ex = S.exhaustive_cost_s;
  $("cost-note").textContent = `참고로 ${S.n_measured.toLocaleString("ko-KR")}개 설정을 모두 재는 데에는 측정 ${fmt(ex.measure / 60, 0)}분과 설정 적용·컴파일 ${fmt(ex.setup_cold / 60, 0)}분, 합쳐 약 ${fmt(ex.total / 60, 0)}분이 듭니다(컴파일 캐시가 없을 때 기준).`;
  if (S.noise) $("noise-note").textContent = `측정 재현성: ${S.noise.n_configs}개 설정을 다른 프로세스에서 다시 쟀을 때 p95 지연 차이는 중앙값 ${fmt(S.noise.latency_spread_median_pct, 1)} %, 최대 ${fmt(S.noise.latency_spread_max_pct, 1)} %였습니다. 예측 오차가 이 수준(1~2 %)까지 내려오면 다시 쟀을 때 생기는 차이와 구분되지 않습니다.`;
  else $("noise-note").hidden = true;
})();
