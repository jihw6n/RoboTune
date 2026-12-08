/* RoboTune live UI: goal -> recommend -> measure -> update. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmt = window.RTCharts.fmtNum;
  let info = null, session = null, recs = null, timer = null;

  function h(tag, cls, text, parent) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  async function api(path, body) {
    const res = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `요청 실패 (${res.status})`);
    return data;
  }
  function goalFromForm() {
    return {
      latency_ms: parseFloat($("g-latency").value) || null,
      memory_gb: $("g-memory-on").checked ? parseFloat($("g-memory").value) || null : null,
      quality_rmse: parseFloat($("g-quality").value) || null,
      objective: $("g-objective").value,
    };
  }
  function sameGoal(a, b) {
    const eq = (x, y) => (x === null || x === undefined ? y === null || y === undefined : Math.abs(x - y) < 1e-9);
    return a && b && eq(a.latency_ms, b.latency) && eq(a.memory_gb, b.memory) && eq(a.quality_rmse, b.quality) && a.objective === b.objective;
  }
  function knobLabel(name) { const k = info.space.find((s) => s.name === name); return k ? k.label : name; }
  function valueLabel(name, value) { const k = info.space.find((s) => s.name === name); return k && k.value_labels[String(value)] ? k.value_labels[String(value)] : String(value); }
  function knobChips(config, changed, parent) {
    const box = h("div", "knobs", null, parent);
    for (const k of info.space) {
      const chip = h("span", "knob" + (changed.includes(k.name) ? " changed" : ""), `${valueLabel(k.name, config[k.name])}`, box);
      chip.title = `${k.label}: ${valueLabel(k.name, config[k.name])}`;
    }
    return box;
  }
  function shortName(row) {
    if (!row.changed.length) return "기준 설정";
    return row.changed.map((k) => valueLabel(k, row.config[k])).join(" · ");
  }
  function setStatus(text, busy, isError) {
    const el = $("status");
    el.textContent = "";
    if (busy) h("span", "spinner", null, el);
    h("span", isError ? "error" : "", text || "", el);
  }

  /* ---- rendering ---- */
  function renderMeta() {
    const el = $("meta");
    el.textContent = "";
    const chip = (label, value, cls) => { const c = h("span", "chip" + (cls ? " " + cls : ""), null, el); c.append(label + " "); h("strong", null, value, c); };
    chip("모델", `${info.model.model_id || "–"} (${fmt(info.model.params_m, 0)} M)`);
    chip("목표 GPU", info.hardware.gpu || "–");
    chip("설정 공간", `${info.space_size.toLocaleString("ko-KR")}개`);
    chip("측정 방식", info.mode === "live" ? "실측 (GPU에서 실행)" : "기록 재생 (스윕 실측값)", info.mode === "live" ? "mode-live" : "mode-replay");
    if (info.use_prior) chip("사전 데이터", `${info.dataset.n_configs}개 실측으로 시작`);
    $("foot-mode").textContent = info.mode === "live"
      ? "측정 방식: 실측 — 각 설정을 이 서버의 GPU에서 별도 프로세스로 실행해 잽니다."
      : `측정 방식: 기록 재생 — GPU를 새로 돌리지 않고, ${info.hardware.gpu || "대상 GPU"}에서 미리 실측해 둔 ${info.dataset.n_configs}개 설정의 값을 그대로 돌려줍니다.`;
  }
  function tile(parent, label, value, unit, delta, good) {
    const t = h("div", "tile", null, parent);
    h("div", "label", label, t);
    const v = h("div", "value", value, t);
    if (unit) h("span", "u", unit, v);
    if (delta) h("div", "delta" + (good ? " good" : ""), delta, t);
  }
  function renderTiles() {
    const el = $("tiles");
    el.textContent = "";
    const base = session.baseline, best = session.best;
    tile(el, "기준 설정 p95 지연", base ? fmt(base.e2e_p95) : "–", base ? "ms" : "", info.stock ? `LeRobot 원본 호출 ${fmt(info.stock.e2e_p95)} ms` : "아직 측정 전");
    if (best) {
      const speed = base ? base.e2e_p95 / best.e2e_p95 : null;
      tile(el, "최선 설정 p95 지연", fmt(best.e2e_p95), "ms", speed ? `기준 대비 ${fmt(speed, 1)}배 빠름 · 편차 ${fmt(best.rmse, 3)}` : `편차 ${fmt(best.rmse, 3)}`, true);
    } else {
      const c = session.closest;
      tile(el, "최선 설정 p95 지연", "–", "", c ? `목표 충족 설정 없음 · 가장 근접 ${fmt(c.e2e_p95)} ms` : "목표 충족 설정 없음");
    }
    tile(el, "실측 횟수", String(session.n_trials), "회", session.first_feasible_at ? `${session.first_feasible_at}번째 측정에서 첫 충족 · 충족 ${session.n_feasible}개` : `전체 ${info.space_size.toLocaleString("ko-KR")}개 중`);
    tile(el, "누적 측정 시간", session.cost_s >= 90 ? fmt(session.cost_s / 60, 1) : fmt(session.cost_s, 0), session.cost_s >= 90 ? "분" : "초", info.mode === "live" ? "설정 적용·컴파일·측정 포함" : "실측 당시 걸린 시간(컴파일 포함)");
  }
  function predCell(td, p, lo, hi, limit, digits) {
    td.textContent = fmt(p, digits);
    if (limit !== null && limit !== undefined && p > limit) td.classList.add("over");
    h("span", "sub", `${fmt(lo, digits)} – ${fmt(hi, digits)}`, td);
  }
  function renderRecs() {
    const wrap = $("rec-table");
    wrap.textContent = "";
    if (!recs) { h("div", "empty", "「추천만 받기」 또는 「자동 튜닝 실행」을 누르세요.", wrap); return; }
    if (recs.note) $("rec-note").textContent = recs.note;
    else $("rec-note").textContent = `실측 ${recs.model ? recs.model.n_train : session.n_ok}개로 학습한 예측 모델이, 아직 측정하지 않은 설정 가운데 고른 후보입니다. 괄호 안은 80 % 예측 구간입니다.`;
    if (!recs.candidates.length) { h("div", "empty", "추천할 후보가 없습니다.", wrap); return; }
    const table = h("table", null, null, wrap);
    const head = h("tr", null, null, h("thead", null, null, table));
    ["#", "설정 (기준과 다른 항목 강조)", "예측 p95 지연 (ms)", "예측 메모리 (GB)", "예측 출력 편차", "목표 충족 확률", ""].forEach((t, i) => { const th = h("th", i === 1 ? "left" : "", t, head); if (i === 1) th.style.textAlign = "left"; });
    const tb = h("tbody", null, null, table);
    const g = session.goal;
    recs.candidates.forEach((c, i) => {
      const tr = h("tr", null, null, tb);
      h("td", null, String(i + 1), tr);
      knobChips(c.config, c.changed, h("td", "left", null, tr));
      if (c.pred) {
        predCell(h("td", null, null, tr), c.pred.e2e_p95, c.pred.e2e_p95_lo, c.pred.e2e_p95_hi, g.latency, undefined);
        predCell(h("td", null, null, tr), c.pred.mem_gb, c.pred.mem_gb_lo, c.pred.mem_gb_hi, g.memory, 2);
        predCell(h("td", null, null, tr), c.pred.rmse, c.pred.rmse_lo, c.pred.rmse_hi, g.quality, 3);
        h("td", null, `${fmt((c.pred.p_feasible || 0) * 100, 0)} %`, tr);
      } else {
        for (let k = 0; k < 4; k++) h("td", "muted", "–", tr);
      }
      const btn = h("button", null, "실측 검증", h("td", null, null, tr));
      btn.type = "button";
      btn.addEventListener("click", () => measure(c.config));
    });
  }
  function verdict(td, row) {
    if (row.status !== "ok") { h("span", "pill fail", "실행 실패", td); td.title = row.error || ""; return; }
    if (row.feasible) { h("span", "pill ok", "목표 충족", td); return; }
    const names = { latency: "지연", memory: "메모리", quality: "편차" };
    const over = Object.keys(row.violations).filter((k) => row.violations[k]).map((k) => names[k]);
    h("span", "pill bad", over.length ? `${over.join("·")} 초과` : "미충족", td);
  }
  function renderHistory() {
    const wrap = $("hist-table");
    wrap.textContent = "";
    const hist = session.history;
    if (!hist.length) { h("div", "empty", "아직 측정한 설정이 없습니다.", wrap); }
    else {
      const table = h("table", null, null, wrap);
      const head = h("tr", null, null, h("thead", null, null, table));
      ["#", "설정", "p95 지연 (ms)", "메모리 (GB)", "출력 편차", "판정", "측정 시간 (초)"].forEach((t, i) => { const th = h("th", null, t, head); if (i === 1) th.style.textAlign = "left"; });
      const tb = h("tbody", null, null, table);
      const g = session.goal, bestKey = session.best ? session.best.key : null;
      hist.slice().reverse().forEach((r) => {
        const tr = h("tr", r.key === bestKey ? "is-best" : "", null, tb);
        h("td", null, String(r.trial), tr);
        knobChips(r.config, r.changed, h("td", "left", null, tr));
        const cell = (value, pred, limit, digits) => {
          const td = h("td", null, value === null || value === undefined ? "–" : fmt(value, digits), tr);
          if (limit !== null && limit !== undefined && value > limit) td.classList.add("over");
          if (pred !== null && pred !== undefined) h("span", "sub", `예측 ${fmt(pred, digits)}`, td);
        };
        cell(r.e2e_p95, r.pred ? r.pred.e2e_p95 : null, g.latency, undefined);
        cell(r.mem_gb, r.pred ? r.pred.mem_gb : null, g.memory, 2);
        cell(r.rmse, r.pred ? r.pred.rmse : null, g.quality, 3);
        verdict(h("td", null, null, tr), r);
        h("td", null, fmt(r.trial_cost_s, 1), tr);
      });
    }
    // best feasible latency after each measurement
    let best = null;
    const pts = hist.map((r) => { if (r.feasible) best = best === null ? r.e2e_p95 : Math.min(best, r.e2e_p95); return { x: r.trial, y: best }; });
    const measured = hist.filter((r) => r.status === "ok").map((r) => ({ x: r.trial, y: r.e2e_p95 }));
    window.RTCharts.line($("chart-best"), {
      title: "측정이 늘수록 찾은 최선 설정",
      subtitle: "목표를 충족한 설정 중 가장 낮은 p95 지연 (ms, 로그 축)",
      series: [
        { key: "best", label: "최선(목표 충족)", short: "최선", color: "var(--series-1)", points: pts, emphasis: true },
        { key: "each", label: "각 측정값", short: "측정값", color: "var(--context-2)", points: measured },
      ],
      xLabel: "실측 횟수", unit: "ms", logY: true, step: false, intX: true,
      refs: session.goal.latency ? [{ y: session.goal.latency, label: `한도 ${fmt(session.goal.latency)}` }] : [],
      empty: "측정을 시작하면 표시됩니다",
    });
    const predPts = hist.filter((r) => r.pred && r.status === "ok").map((r) => ({ x: r.pred.e2e_p95, y: r.e2e_p95, label: `#${r.trial} ${shortName(r)}` }));
    let sub = "측정 전에 모델이 낸 예측과 실제 측정값 (로그 축)";
    if (predPts.length) {
      const mape = predPts.reduce((a, p) => a + Math.abs(p.x - p.y) / p.y, 0) / predPts.length * 100;
      sub += ` · 평균 오차 ${fmt(mape, 1)} % (${predPts.length}개)`;
    }
    window.RTCharts.scatter($("chart-pred"), { title: "예측 대 실측 p95 지연", subtitle: sub, points: predPts, xLabel: "예측 (ms)", yLabel: "실측 (ms)", empty: "예측 모델이 생긴 뒤 측정한 설정부터 표시됩니다" });
  }
  function renderStages() {
    const rows = [];
    const add = (row, label) => {
      if (!row || row.status !== "ok") return;
      const values = {};
      info.stages.forEach((s) => { values[s.id] = row[`${s.id}_ms`]; });
      const name = shortName(row);
      rows.push({ label, sub: label === "기준 설정" ? "" : name.length <= 26 ? name : `기준과 ${row.changed.length}개 항목 다름`, values });
    };
    add(session.baseline, "기준 설정");
    if (session.best && (!session.baseline || session.best.key !== session.baseline.key)) add(session.best, "최선 설정");
    else if (!session.best && session.closest && (!session.baseline || session.closest.key !== session.baseline.key)) add(session.closest, "가장 근접한 설정");
    const colors = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--context-1)"];
    const el = $("chart-stage");
    if (!rows.length) { el.textContent = ""; h("div", "empty", "기준 설정을 측정하면 표시됩니다.", el); return; }
    window.RTCharts.stackedBars(el, {
      title: "추론 1회의 단계별 시간", subtitle: "단계 사이마다 GPU를 동기화해 잰 중앙값 (ms)", unit: "ms",
      series: info.stages.map((s, i) => ({ key: s.id, label: s.label, color: colors[i] })), rows,
    });
  }
  function renderAll() {
    renderTiles(); renderRecs(); renderHistory(); renderStages();
    const running = session.job && session.job.running;
    ["btn-tune", "btn-recommend", "btn-reset"].forEach((id) => { $(id).disabled = running; });
    document.querySelectorAll("#rec-table button").forEach((b) => { b.disabled = running; });
    $("btn-cancel").hidden = !(running && session.job.kind === "tune");
    if (running) setStatus(session.job.message || "실행 중…", true);
    else if (session.job && session.job.error) setStatus(session.job.error, false, true);
    else if (session.job && session.job.message) setStatus(session.job.message, false);
  }

  /* ---- actions ---- */
  async function refresh() {
    session = await api("/api/session");
    renderAll();
    return session;
  }
  function poll() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      try {
        const s = await refresh();
        if (s.job.running) poll();
        else { try { recs = await api("/api/recommend?k=5", {}); } catch (e) { /* keep previous */ } renderAll(); }
      } catch (e) { setStatus(e.message, false, true); }
    }, 700);
  }
  async function ensureGoal() {
    const goal = goalFromForm();
    if (!sameGoal(goal, session.goal)) {
      session = await api("/api/session/reset", { goal, keep_history: true });
      recs = null;
    }
  }
  async function recommend() {
    try { await ensureGoal(); recs = await api("/api/recommend?k=5", {}); await refresh(); if (!session.job.running) setStatus("추천 후보를 갱신했습니다.", false); }
    catch (e) { setStatus(e.message, false, true); }
  }
  async function measure(config) {
    try { await ensureGoal(); await api("/api/measure", { config }); setStatus("설정을 적용하고 실측하는 중…", true); poll(); }
    catch (e) { setStatus(e.message, false, true); }
  }
  async function tune() {
    try {
      await ensureGoal();
      await api("/api/tune", { budget: parseInt($("g-budget").value, 10) || 15, stop_at_first: false, patience: 6 });
      setStatus("자동 튜닝을 시작합니다…", true);
      poll();
    } catch (e) { setStatus(e.message, false, true); }
  }
  async function reset() {
    try { session = await api("/api/session/reset", { goal: goalFromForm(), keep_history: false }); recs = null; session.job = { running: false }; renderAll(); setStatus("목표를 적용하고 기록을 비웠습니다.", false); }
    catch (e) { setStatus(e.message, false, true); }
  }

  async function boot() {
    try {
      info = await api("/api/info");
      renderMeta();
      session = await api("/api/session");
      const g = session.goal;
      if (g.latency) $("g-latency").value = g.latency;
      if (g.quality) $("g-quality").value = g.quality;
      $("g-memory-on").checked = g.memory !== null && g.memory !== undefined;
      if (g.memory) $("g-memory").value = g.memory;
      $("g-memory").disabled = !$("g-memory-on").checked;
      $("g-objective").value = g.objective;
      renderAll();
      if (session.job.running) poll();
    } catch (e) { setStatus(`서버에 연결하지 못했습니다: ${e.message}`, false, true); }
  }
  $("g-memory-on").addEventListener("change", () => { $("g-memory").disabled = !$("g-memory-on").checked; });
  $("goal-form").addEventListener("submit", (evt) => evt.preventDefault());
  $("btn-recommend").addEventListener("click", recommend);
  $("btn-tune").addEventListener("click", tune);
  $("btn-reset").addEventListener("click", reset);
  $("btn-cancel").addEventListener("click", () => api("/api/job/cancel", {}).catch(() => {}));
  boot();
})();
