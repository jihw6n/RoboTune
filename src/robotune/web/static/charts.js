/* RoboTune charts: small dependency-free SVG charts.
 * Shared by the live UI and the static report. Every chart ships a legend (when it has more than
 * one series), hover/focus tooltips and a table view; text always uses the ink tokens. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";

  function svg(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const k in attrs || {}) node.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(node);
    return node;
  }
  function html(tag, cls, text, parent) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  function fmtNum(v, digits) {
    if (v === null || v === undefined || !isFinite(v)) return "–";
    const d = digits !== undefined ? digits : Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2;
    return Number(v).toLocaleString("ko-KR", { minimumFractionDigits: d, maximumFractionDigits: d });
  }
  function niceTicks(min, max, count, integer) {
    if (!(max > min)) max = min + 1;
    const raw = (max - min) / Math.max(count, 1);
    const pow = Math.pow(10, Math.floor(Math.log10(raw)));
    let step = (integer ? [1, 2, 5, 10] : [1, 2, 2.5, 5, 10]).map((m) => m * pow).find((s) => s >= raw) || 10 * pow;
    if (integer) step = Math.max(1, Math.round(step));
    const out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(Math.round(v / step) * step);
    return out;
  }
  function logTicks(min, max) {
    // denser multipliers when the range covers less than ~1.5 decades, so short ranges still get ticks
    const mult = max / min < 30 ? [1, 1.5, 2, 3, 4, 5, 6, 8] : [1, 2, 5];
    const out = [];
    for (let p = Math.floor(Math.log10(min)); p <= Math.ceil(Math.log10(max)); p++) {
      for (const m of mult) {
        const v = m * Math.pow(10, p);
        if (v >= min * 0.999 && v <= max * 1.001) out.push(v);
      }
    }
    return out;
  }

  /* ---- shared frame: title, legend, body with tooltip, table view ---- */
  function frame(root, opts) {
    root.textContent = "";
    root.classList.add("chart");
    const head = html("div", "chart-head", null, root);
    const titles = html("div", null, null, head);
    if (opts.title) html("div", "chart-title", opts.title, titles);
    if (opts.subtitle) html("div", "chart-sub", opts.subtitle, titles);
    const series = opts.series || [];
    if (series.length >= 2) {
      const legend = html("div", "legend", null, root);
      legend.setAttribute("aria-label", "범례");
      for (const s of series) {
        const key = html("span", "key", null, legend);
        const sw = html("span", opts.lineKeys ? "linekey" : "swatch", null, key);
        if (opts.lineKeys) sw.style.borderTopColor = s.color;
        else sw.style.background = s.color;
        html("span", null, s.label, key);
      }
    }
    const body = html("div", "chart-body", null, root);
    const tip = html("div", "tooltip", null, body);
    tip.hidden = true;
    const toggle = html("button", "table-toggle quiet", "표로 보기", root);
    toggle.type = "button";
    const tableWrap = html("div", "table-wrap", null, root);
    tableWrap.hidden = true;
    toggle.addEventListener("click", () => {
      tableWrap.hidden = !tableWrap.hidden;
      toggle.textContent = tableWrap.hidden ? "표로 보기" : "표 숨기기";
    });
    function setTable(columns, rows) {
      tableWrap.textContent = "";
      const table = html("table", null, null, tableWrap);
      const tr = html("tr", null, null, html("thead", null, null, table));
      columns.forEach((c) => html("th", null, c, tr));
      const tb = html("tbody", null, null, table);
      rows.forEach((r) => {
        const row = html("tr", null, null, tb);
        r.forEach((c) => html("td", null, c, row));
      });
    }
    function showTip(x, y, title, rows) {
      tip.textContent = "";
      if (title) html("div", "tt-title", title, tip);
      for (const r of rows) {
        const row = html("div", "tt-row", null, tip);
        const key = html("span", "tt-key", null, row);
        if (r.color) html("span", "tt-line", null, key).style.borderTopColor = r.color;
        html("span", null, r.label, key);
        html("strong", null, r.value, row);
      }
      tip.hidden = false;
      const bw = body.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
      let left = x + 14;
      if (left + tw > bw) left = Math.max(0, x - tw - 14);
      tip.style.left = left + "px";
      tip.style.top = Math.max(0, y - th - 10) + "px";
    }
    function hideTip() { tip.hidden = true; }
    return { body, setTable, showTip, hideTip, width: Math.max(280, body.clientWidth || root.clientWidth || 600) };
  }
  function scaleLinear(d0, d1, r0, r1) {
    const f = (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
    f.invert = (p) => d0 + ((p - r0) / (r1 - r0 || 1)) * (d1 - d0);
    return f;
  }
  function scaleLog(d0, d1, r0, r1) {
    const l0 = Math.log10(d0), l1 = Math.log10(d1);
    return (v) => r0 + ((Math.log10(Math.max(v, d0 * 1e-6)) - l0) / (l1 - l0 || 1)) * (r1 - r0);
  }
  function localPoint(evt, node) {
    const r = node.getBoundingClientRect();
    return { x: evt.clientX - r.left, y: evt.clientY - r.top, w: r.width, h: r.height };
  }
  function rerender(root, draw) {
    draw();
    if (root._rtObserver) root._rtObserver.disconnect();
    let last = root.clientWidth;
    root._rtObserver = new ResizeObserver(() => {
      if (Math.abs(root.clientWidth - last) > 8) { last = root.clientWidth; draw(); }
    });
    root._rtObserver.observe(root);
  }

  /* ---- horizontal stacked bars: one row per config, one segment per stage ---- */
  function stackedBars(root, opts) {
    rerender(root, () => {
      const f = frame(root, opts);
      const unit = opts.unit || "";
      const rows = opts.rows, series = opts.series;
      const total = (r) => series.reduce((a, s) => a + (r.values[s.key] || 0), 0);
      const max = opts.max || Math.max(...rows.map(total), 1e-9);
      const W = f.width, labelW = Math.min(190, Math.max(96, W * 0.26)), right = 64, top = 8, rowH = 44, barH = 20;
      const H = top + rows.length * rowH + 26;
      const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "stacked bars" }, f.body);
      const x = scaleLinear(0, max * 1.02, labelW, W - right);
      const ticks = niceTicks(0, max, Math.max(2, Math.floor((W - labelW - right) / 90)));
      for (const t of ticks) {
        svg("line", { class: "grid", x1: x(t), x2: x(t), y1: top, y2: H - 24 }, s);
        svg("text", { x: x(t), y: H - 8, "text-anchor": "middle" }, s).textContent = fmtNum(t, 0);
      }
      svg("text", { x: W - right + 6, y: H - 8 }, s).textContent = unit;
      rows.forEach((r, i) => {
        const y = top + i * rowH + (rowH - barH) / 2;
        const name = svg("text", { x: 0, y: y + (r.sub ? 7 : 14), class: "strong" }, s);
        name.textContent = r.label;
        if (r.sub) svg("text", { x: 0, y: y + 21 }, s).textContent = r.sub;
        let acc = 0;
        const present = series.filter((sr) => (r.values[sr.key] || 0) > 0);
        present.forEach((sr, j) => {
          const v = r.values[sr.key];
          const x0 = x(acc) + (j ? 1 : 0), x1 = x(acc + v) - (j < present.length - 1 ? 1 : 0);
          acc += v;
          const w = Math.max(1, x1 - x0);
          const lastSeg = j === present.length - 1;
          const g = svg("g", { class: "mark", tabindex: 0, role: "img", "aria-label": `${r.label} ${sr.label} ${fmtNum(v)} ${unit}` }, s);
          const rr = Math.min(4, w / 2);
          const d = lastSeg
            ? `M${x0},${y} h${w - rr} a${rr},${rr} 0 0 1 ${rr},${rr} v${barH - 2 * rr} a${rr},${rr} 0 0 1 ${-rr},${rr} h${-(w - rr)} z`
            : `M${x0},${y} h${w} v${barH} h${-w} z`;
          svg("path", { d, fill: sr.color }, g);
          const label = svg("text", { x: x0 + 6, y: y + 14, class: "inside" }, g);
          label.textContent = fmtNum(v);
          if (label.getComputedTextLength() + 12 > w) label.remove();
          svg("rect", { class: "hit", x: x0 - 1, y: y - 6, width: w + 2, height: barH + 12 }, g);
          const show = (evt) => {
            const p = evt && evt.clientX !== undefined ? localPoint(evt, f.body) : { x: ((x0 + w / 2) / W) * f.body.clientWidth, y: (y / H) * f.body.clientHeight };
            f.showTip(p.x, p.y, r.label, [{ label: sr.label, value: `${fmtNum(v)} ${unit}`, color: sr.color }, { label: "비중", value: `${fmtNum((v / total(r)) * 100, 0)} %` }]);
          };
          g.addEventListener("pointermove", show);
          g.addEventListener("focus", () => show());
          g.addEventListener("pointerleave", f.hideTip);
          g.addEventListener("blur", f.hideTip);
        });
        svg("text", { x: x(acc) + 6, y: y + 14, class: "strong" }, s).textContent = `${fmtNum(acc)}`;
      });
      svg("line", { class: "axis", x1: labelW, x2: labelW, y1: top, y2: H - 24 }, s);
      f.setTable(["설정", ...series.map((sr) => `${sr.label} (${unit})`), `합계 (${unit})`], rows.map((r) => [r.label, ...series.map((sr) => fmtNum(r.values[sr.key])), fmtNum(total(r))]));
    });
  }

  /* ---- grouped horizontal bars: one group per scenario, one thin bar per strategy ---- */
  function groupedBars(root, opts) {
    rerender(root, () => {
      const f = frame(root, opts);
      const series = opts.series, groups = opts.groups, unit = opts.unit || "";
      const fmt = opts.fmt || ((v) => fmtNum(v, 0));
      const vals = groups.flatMap((g) => series.map((sr) => g.values[sr.key])).filter((v) => v !== null && v !== undefined && isFinite(v));
      const max = opts.max || Math.max(...vals, 1e-9);
      const W = f.width, labelW = Math.min(230, Math.max(110, W * 0.3)), right = 86, top = 8, barH = 12, gap = 2, pad = 12;
      const groupH = series.length * (barH + gap) + pad;
      const H = top + groups.length * groupH + 26;
      const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "grouped bars" }, f.body);
      const x = scaleLinear(0, max * 1.02, labelW, W - right);
      for (const t of niceTicks(0, max, Math.max(2, Math.floor((W - labelW - right) / 90)), opts.intTicks)) {
        svg("line", { class: "grid", x1: x(t), x2: x(t), y1: top, y2: H - 24 }, s);
        svg("text", { x: x(t), y: H - 8, "text-anchor": "middle" }, s).textContent = fmtNum(t, 0);
      }
      svg("text", { x: W - right + 6, y: H - 8 }, s).textContent = unit;
      groups.forEach((g, i) => {
        const y0 = top + i * groupH + pad / 2;
        svg("text", { x: 0, y: y0 + 11, class: "strong" }, s).textContent = g.label;
        if (g.sub) svg("text", { x: 0, y: y0 + 26 }, s).textContent = g.sub;
        series.forEach((sr, j) => {
          const v = g.values[sr.key];
          const y = y0 + j * (barH + gap);
          const capped = g.capped && g.capped[sr.key];
          const w = v === null || v === undefined ? 0 : Math.max(2, x(v) - labelW);
          const grp = svg("g", { class: "mark", tabindex: 0, role: "img", "aria-label": `${g.label} ${sr.label} ${v === null ? "없음" : fmt(v)} ${unit}` }, s);
          const rr = Math.min(4, w / 2);
          if (w > 0) svg("path", { d: `M${labelW},${y} h${w - rr} a${rr},${rr} 0 0 1 ${rr},${rr} v${barH - 2 * rr} a${rr},${rr} 0 0 1 ${-rr},${rr} h${-(w - rr)} z`, fill: sr.color }, grp);
          const txt = svg("text", { x: labelW + w + 6, y: y + 10, class: sr.emphasis ? "strong" : "" }, grp);
          txt.textContent = (v === null || v === undefined ? "찾지 못함" : (capped ? "> " : "") + fmt(v)) + (W > 520 ? `  ${sr.short || sr.label}` : "");
          svg("rect", { class: "hit", x: labelW, y: y - 1, width: W - labelW, height: barH + 2 }, grp);
          const show = (evt) => {
            const p = evt && evt.clientX !== undefined ? localPoint(evt, f.body) : { x: ((labelW + w) / W) * f.body.clientWidth, y: (y / H) * f.body.clientHeight };
            const rows = [{ label: sr.label, value: v === null || v === undefined ? "찾지 못함" : `${capped ? "> " : ""}${fmt(v)} ${unit}`, color: sr.color }];
            if (g.notes && g.notes[sr.key]) rows.push({ label: "참고", value: g.notes[sr.key] });
            f.showTip(p.x, p.y, g.label, rows);
          };
          grp.addEventListener("pointermove", show);
          grp.addEventListener("focus", () => show());
          grp.addEventListener("pointerleave", f.hideTip);
          grp.addEventListener("blur", f.hideTip);
        });
      });
      svg("line", { class: "axis", x1: labelW, x2: labelW, y1: top, y2: H - 24 }, s);
      f.setTable(["시나리오", ...series.map((sr) => `${sr.label} (${unit})`)], groups.map((g) => [g.label + (g.sub ? ` — ${g.sub}` : ""), ...series.map((sr) => { const v = g.values[sr.key]; return v === null || v === undefined ? "찾지 못함" : (g.capped && g.capped[sr.key] ? "> " : "") + fmt(v); })]));
    });
  }

  /* ---- line chart: crosshair snaps to the nearest x, one tooltip lists every series ---- */
  function line(root, opts) {
    rerender(root, () => {
      const f = frame(root, Object.assign({ lineKeys: true }, opts));
      const series = opts.series.filter((sr) => sr.points.length);
      const all = series.flatMap((sr) => sr.points).filter((p) => p.y !== null && isFinite(p.y));
      const W = f.width, left = 46, right = opts.endLabels === false ? 16 : Math.min(150, W * 0.24), top = 12, bottom = 40, H = Math.max(220, Math.min(320, W * 0.5));
      const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "line chart" }, f.body);
      if (!all.length) { svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }, s).textContent = opts.empty || "표시할 데이터가 없습니다"; f.setTable([], []); return; }
      const xs = all.map((p) => p.x), ys = all.map((p) => p.y).concat((opts.refs || []).map((r) => r.y));
      const xMin = Math.min(...xs), xMax = Math.max(...xs);
      const yMin = opts.logY ? Math.min(...ys) * 0.85 : opts.yMin !== undefined ? opts.yMin : Math.min(...ys), yMax = Math.max(...ys) * (opts.logY ? 1.15 : 1.06);
      const x = opts.logX ? scaleLog(xMin, xMax, left, W - right) : scaleLinear(xMin, xMax === xMin ? xMin + 1 : xMax, left, W - right);
      const y = opts.logY ? scaleLog(yMin, yMax, H - bottom, top) : scaleLinear(yMin, yMax, H - bottom, top);
      const yFmt = opts.yFmt || ((v) => fmtNum(v)), xFmt = opts.xFmt || ((v) => fmtNum(v, 0));
      for (const t of opts.logY ? logTicks(yMin, yMax) : niceTicks(yMin, yMax, 4)) {
        svg("line", { class: "grid", x1: left, x2: W - right, y1: y(t), y2: y(t) }, s);
        svg("text", { x: left - 6, y: y(t) + 4, "text-anchor": "end" }, s).textContent = yFmt(t);
      }
      const xt = opts.xTicks || (opts.logX ? logTicks(xMin, xMax) : niceTicks(xMin, xMax, Math.max(2, Math.floor((W - left - right) / 70)), opts.intX));
      for (const t of xt) svg("text", { x: x(t), y: H - bottom + 16, "text-anchor": "middle" }, s).textContent = xFmt(t);
      svg("line", { class: "axis", x1: left, x2: W - right, y1: H - bottom, y2: H - bottom }, s);
      if (opts.xLabel) svg("text", { x: (left + W - right) / 2, y: H - 6, "text-anchor": "middle" }, s).textContent = opts.xLabel;
      if (opts.yLabel) svg("text", { x: 0, y: 9 }, s).textContent = opts.yLabel;
      for (const r of opts.refs || []) {
        svg("line", { class: "axis", x1: left, x2: W - right, y1: y(r.y), y2: y(r.y) }, s);
        svg("text", { x: W - right - 4, y: y(r.y) - 5, class: "strong", "text-anchor": "end" }, s).textContent = r.label;
      }
      const ends = [];
      for (const sr of series) {
        const pts = sr.points.filter((p) => p.y !== null && isFinite(p.y));
        if (!pts.length) continue;
        let d = "";
        pts.forEach((p, i) => {
          if (!i) d += `M${x(p.x)},${y(p.y)}`;
          else d += opts.step ? `H${x(p.x)}V${y(p.y)}` : `L${x(p.x)},${y(p.y)}`;
        });
        svg("path", { d, fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, s);
        if (opts.markers !== false && pts.length <= 40) for (const p of pts) svg("circle", { cx: x(p.x), cy: y(p.y), r: 4, fill: sr.color, stroke: "var(--surface)", "stroke-width": 2 }, s);
        const last = pts[pts.length - 1];
        if (opts.markers === false || pts.length > 40) svg("circle", { cx: x(last.x), cy: y(last.y), r: 4, fill: sr.color, stroke: "var(--surface)", "stroke-width": 2 }, s);
        ends.push({ sr, y: y(last.y), x: x(last.x), value: last.y });
      }
      if (opts.endLabels !== false && ends.length <= 4) {
        ends.sort((a, b) => a.y - b.y);
        let prev = -1e9;
        const collide = ends.some((e) => { const c = e.y - prev < 13; prev = e.y; return c; });
        if (!collide) for (const e of ends) svg("text", { x: e.x + 9, y: e.y + 4, class: e.sr.emphasis ? "strong" : "" }, s).textContent = `${yFmt(e.value)}${series.length > 1 ? " " + (e.sr.short || e.sr.label) : ""}`;
      }
      const cross = svg("line", { class: "axis", y1: top, y2: H - bottom, x1: 0, x2: 0, visibility: "hidden" }, s);
      const hit = svg("rect", { class: "hit", x: left, y: top, width: W - left - right, height: H - top - bottom, tabindex: 0 }, s);
      const uniqX = Array.from(new Set(xs)).sort((a, b) => a - b);
      const showAt = (xv, px, py) => {
        cross.setAttribute("x1", x(xv)); cross.setAttribute("x2", x(xv)); cross.setAttribute("visibility", "visible");
        const rows = series.map((sr) => { const p = sr.points.find((q) => q.x === xv); return p && p.y !== null && isFinite(p.y) ? { label: sr.label, value: yFmt(p.y) + (opts.unit ? " " + opts.unit : ""), color: sr.color } : null; }).filter(Boolean);
        f.showTip(px, py, `${opts.xLabel || "x"} ${xFmt(xv)}`, rows);
      };
      hit.addEventListener("pointermove", (evt) => {
        const p = localPoint(evt, f.body), px = (p.x / p.w) * W;
        let best = uniqX[0];
        for (const v of uniqX) if (Math.abs(x(v) - px) < Math.abs(x(best) - px)) best = v;
        showAt(best, p.x, p.y);
      });
      let focusIdx = uniqX.length - 1;
      hit.addEventListener("focus", () => showAt(uniqX[focusIdx], (x(uniqX[focusIdx]) / W) * f.body.clientWidth, 40));
      hit.addEventListener("keydown", (evt) => {
        if (evt.key !== "ArrowLeft" && evt.key !== "ArrowRight") return;
        focusIdx = Math.max(0, Math.min(uniqX.length - 1, focusIdx + (evt.key === "ArrowRight" ? 1 : -1)));
        showAt(uniqX[focusIdx], (x(uniqX[focusIdx]) / W) * f.body.clientWidth, 40);
        evt.preventDefault();
      });
      const hide = () => { cross.setAttribute("visibility", "hidden"); f.hideTip(); };
      hit.addEventListener("pointerleave", hide);
      hit.addEventListener("blur", hide);
      f.setTable([opts.xLabel || "x", ...series.map((sr) => sr.label)], uniqX.map((xv) => [xFmt(xv), ...series.map((sr) => { const p = sr.points.find((q) => q.x === xv); return p && p.y !== null && isFinite(p.y) ? yFmt(p.y) : "–"; })]));
    });
  }

  /* ---- scatter: predicted vs measured, nearest-point hover ---- */
  function scatter(root, opts) {
    rerender(root, () => {
      const f = frame(root, opts);
      const pts = opts.points.filter((p) => isFinite(p.x) && isFinite(p.y) && p.x > 0 && p.y > 0);
      const W = f.width, left = 50, right = 18, top = 12, bottom = 40, H = Math.max(240, Math.min(340, W * 0.62));
      const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "scatter" }, f.body);
      if (!pts.length) { svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }, s).textContent = opts.empty || "표시할 데이터가 없습니다"; f.setTable([], []); return; }
      const lo = Math.min(...pts.map((p) => Math.min(p.x, p.y))) * 0.85, hi = Math.max(...pts.map((p) => Math.max(p.x, p.y))) * 1.15;
      const x = scaleLog(lo, hi, left, W - right), y = scaleLog(lo, hi, H - bottom, top);
      const fmt = opts.fmt || ((v) => fmtNum(v));
      for (const t of logTicks(lo, hi)) {
        svg("line", { class: "grid", x1: left, x2: W - right, y1: y(t), y2: y(t) }, s);
        svg("text", { x: left - 6, y: y(t) + 4, "text-anchor": "end" }, s).textContent = fmtNum(t, t < 1 ? 2 : 0);
        svg("text", { x: x(t), y: H - bottom + 16, "text-anchor": "middle" }, s).textContent = fmtNum(t, t < 1 ? 2 : 0);
      }
      svg("line", { class: "axis", x1: left, x2: W - right, y1: H - bottom, y2: H - bottom }, s);
      svg("line", { class: "axis", x1: x(lo), y1: y(lo), x2: x(hi), y2: y(hi) }, s);
      svg("text", { x: x(hi) - 4, y: y(hi) + 14, "text-anchor": "end" }, s).textContent = "예측 = 실측";
      if (opts.xLabel) svg("text", { x: (left + W - right) / 2, y: H - 6, "text-anchor": "middle" }, s).textContent = opts.xLabel;
      if (opts.yLabel) svg("text", { x: 0, y: 9 }, s).textContent = opts.yLabel;
      const dots = pts.map((p) => svg("circle", { class: "mark", cx: x(p.x), cy: y(p.y), r: 4, fill: opts.color || "var(--series-1)", stroke: "var(--surface)", "stroke-width": 2 }, s));
      const hit = svg("rect", { class: "hit", x: left, y: top, width: W - left - right, height: H - top - bottom, tabindex: 0 }, s);
      const show = (i, px, py) => {
        dots.forEach((d, j) => d.setAttribute("r", j === i ? 6 : 4));
        const p = pts[i];
        f.showTip(px, py, p.label || "", [{ label: opts.xLabel || "x", value: fmt(p.x) }, { label: opts.yLabel || "y", value: fmt(p.y) }, { label: "오차", value: `${p.y >= p.x ? "+" : ""}${fmtNum(((p.y - p.x) / p.x) * 100, 1)} %` }]);
      };
      hit.addEventListener("pointermove", (evt) => {
        const p = localPoint(evt, f.body), px = (p.x / p.w) * W, py = (p.y / p.h) * H;
        let best = 0, bd = Infinity;
        pts.forEach((q, i) => { const d = Math.hypot(x(q.x) - px, y(q.y) - py); if (d < bd) { bd = d; best = i; } });
        show(best, p.x, p.y);
      });
      let fi = 0;
      hit.addEventListener("focus", () => show(fi, (x(pts[fi].x) / W) * f.body.clientWidth, (y(pts[fi].y) / H) * f.body.clientHeight));
      hit.addEventListener("keydown", (evt) => {
        if (evt.key !== "ArrowLeft" && evt.key !== "ArrowRight") return;
        fi = (fi + (evt.key === "ArrowRight" ? 1 : pts.length - 1)) % pts.length;
        show(fi, (x(pts[fi].x) / W) * f.body.clientWidth, (y(pts[fi].y) / H) * f.body.clientHeight);
        evt.preventDefault();
      });
      const hide = () => { dots.forEach((d) => d.setAttribute("r", 4)); f.hideTip(); };
      hit.addEventListener("pointerleave", hide);
      hit.addEventListener("blur", hide);
      f.setTable(["설정", opts.xLabel || "x", opts.yLabel || "y", "오차 (%)"], pts.map((p) => [p.label || "", fmt(p.x), fmt(p.y), fmtNum(((p.y - p.x) / p.x) * 100, 1)]));
    });
  }

  window.RTCharts = { stackedBars, groupedBars, line, scatter, fmtNum };
})();
