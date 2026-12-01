const LAYER_STAGES = [
  "attn_rms", "qkv", "rope", "kv_push", "attn",
  "o_proj", "mlp_rms", "gate_up", "swiglu", "down",
];

const TOP_STAGES = ["embed", "final_rms", "lm_head", "logits_d2h"];

const MAX_COMPARE = 6;
const RUN_COLORS = [
  "#7bc47f",
  "#e0b35a",
  "#6db3f2",
  "#d989b5",
  "#c4d46c",
  "#f0a07a",
];

const $ = (id) => document.getElementById(id);
const statusEl = $("status");
const fileListEl = $("file-list");
const statsEl = $("stats");
const legendEl = $("legend");
const compareBarEl = $("compare-bar");
const deltaHeatBlock = $("block-delta-heat");

/** @type {{id:string,name:string,rows:any[],analysis:any,color:string,source:'server'|'upload'}[]} */
let runs = [];
let baselineId = null;
/** heat focus when no baseline, or which non-baseline to show Δ against baseline */
let focusId = null;
/** server file name -> selected */
const selectedServer = new Set();

function setStatus(msg) {
  statusEl.textContent = msg || "";
}

function parseJsonl(text) {
  const rows = [];
  for (const line of text.split(/\r?\n/)) {
    const s = line.trim();
    if (!s) continue;
    try {
      rows.push(JSON.parse(s));
    } catch {
      /* skip bad line */
    }
  }
  return rows;
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const i = (sorted.length - 1) * p;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  if (lo === hi) return sorted[lo];
  return sorted[lo] * (hi - i) + sorted[hi] * (i - lo);
}

function analyze(rows) {
  const totals = rows.map((r) => Number(r.total_ms) || 0);
  const sorted = [...totals].sort((a, b) => a - b);
  const device = rows[0]?.device || "?";

  const stageSum = Object.create(null);
  for (const name of TOP_STAGES) stageSum[name] = 0;

  const layerAcc = [];
  let nLayers = 0;

  for (const r of rows) {
    const st = r.stages || {};
    for (const name of TOP_STAGES) {
      stageSum[name] += Number(st[name]) || 0;
    }
    const layers = Array.isArray(st.layers) ? st.layers : [];
    nLayers = Math.max(nLayers, layers.length);
    layers.forEach((layer, idx) => {
      if (!layerAcc[idx]) {
        layerAcc[idx] = Object.create(null);
        for (const s of LAYER_STAGES) layerAcc[idx][s] = 0;
      }
      for (const s of LAYER_STAGES) {
        layerAcc[idx][s] += Number(layer[s]) || 0;
      }
    });
  }

  const n = rows.length || 1;
  const stageAvg = {};
  for (const name of TOP_STAGES) stageAvg[name] = stageSum[name] / n;

  for (const s of LAYER_STAGES) {
    let sum = 0;
    for (let L = 0; L < nLayers; L++) sum += (layerAcc[L]?.[s] || 0);
    stageAvg[`Σ ${s}`] = sum / n;
  }

  const layerAvg = layerAcc.map((bucket) => {
    const o = {};
    for (const s of LAYER_STAGES) o[s] = (bucket[s] || 0) / n;
    return o;
  });

  const sumMs = totals.reduce((a, b) => a + b, 0);
  const mean = sumMs / n;
  /* 每行 = 一次 decode step；吞吐 = 1000 / mean_ms */
  const tok_s = mean > 0 ? 1000 / mean : 0;

  return {
    n: rows.length,
    device,
    mean,
    sumMs,
    tok_s,
    p50: percentile(sorted, 0.5),
    p95: percentile(sorted, 0.95),
    max: sorted[sorted.length - 1] || 0,
    totals,
    stageAvg,
    layerAvg,
  };
}

function shortName(name) {
  return name.replace(/-verbose\.jsonl$/i, "").replace(/\.jsonl$/i, "");
}

function nextColor() {
  const used = new Set(runs.map((r) => r.color));
  return RUN_COLORS.find((c) => !used.has(c)) || RUN_COLORS[runs.length % RUN_COLORS.length];
}

function getBaseline() {
  return baselineId ? runs.find((r) => r.id === baselineId) : null;
}

function getFocusRun() {
  if (focusId) {
    const f = runs.find((r) => r.id === focusId);
    if (f) return f;
  }
  const base = getBaseline();
  if (base) return base;
  return runs[0] || null;
}

function ensureFocus() {
  if (!runs.length) {
    focusId = null;
    baselineId = null;
    return;
  }
  if (baselineId && !runs.some((r) => r.id === baselineId)) baselineId = null;
  if (focusId && !runs.some((r) => r.id === focusId)) focusId = null;
  if (!focusId) focusId = baselineId || runs[0].id;
}

function addRun(name, rows, source, id) {
  if (!rows.length) {
    setStatus("文件为空或没有有效 JSONL 行");
    return null;
  }
  if (runs.length >= MAX_COMPARE) {
    setStatus(`对比最多 ${MAX_COMPARE} 个文件，请先取消勾选`);
    return null;
  }
  const runId = id || `${source}:${name}`;
  if (runs.some((r) => r.id === runId)) {
    focusId = runId;
    renderCompare();
    return runs.find((r) => r.id === runId);
  }
  const run = {
    id: runId,
    name,
    rows,
    analysis: analyze(rows),
    color: nextColor(),
    source,
  };
  runs.push(run);
  focusId = run.id;
  if (source === "server") selectedServer.add(name);
  renderCompare();
  return run;
}

function removeRun(id) {
  const run = runs.find((r) => r.id === id);
  if (!run) return;
  runs = runs.filter((r) => r.id !== id);
  if (run.source === "server") selectedServer.delete(run.name);
  if (baselineId === id) baselineId = null;
  if (focusId === id) focusId = null;
  ensureFocus();
  renderCompare();
}

function setBaseline(id) {
  if (!runs.some((r) => r.id === id)) return;
  baselineId = id;
  if (focusId === id) {
    const other = runs.find((r) => r.id !== id);
    if (other) focusId = other.id;
  }
  renderCompare();
}

function drawLines(canvas, series) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 960;
  const cssH = 280;
  canvas.width = Math.floor(cssW * dpr);
  canvas.height = Math.floor(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const pad = { l: 48, r: 16, t: 16, b: 32 };
  const w = cssW - pad.l - pad.r;
  const h = cssH - pad.t - pad.b;
  ctx.clearRect(0, 0, cssW, cssH);

  ctx.fillStyle = "rgba(232,238,223,0.08)";
  ctx.fillRect(pad.l, pad.t, w, h);

  const all = series.flatMap((s) => s.values);
  if (!all.length) return;
  const max = Math.max(...all, 1e-6);
  const min = 0;
  const maxLen = Math.max(...series.map((s) => s.values.length), 1);

  ctx.strokeStyle = "rgba(232,238,223,0.15)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (h * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + w, y);
    ctx.stroke();
    const v = max - ((max - min) * i) / 4;
    ctx.fillStyle = "#9aa890";
    ctx.font = "12px IBM Plex Sans, sans-serif";
    ctx.fillText(v.toFixed(1), 8, y + 4);
  }

  for (const s of series) {
    if (!s.values.length) continue;
    ctx.beginPath();
    s.values.forEach((v, i) => {
      const x = pad.l + (w * i) / Math.max(maxLen - 1, 1);
      const y = pad.t + h - ((v - min) / (max - min)) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.id === focusId ? 2.5 : 1.75;
    ctx.globalAlpha = s.id === focusId || !focusId ? 1 : 0.75;
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

function stageEntryOrder(stageAvgMap) {
  const keys = new Set();
  for (const m of stageAvgMap) {
    for (const k of Object.keys(m)) keys.add(k);
  }
  return [...keys].sort((a, b) => {
    const maxA = Math.max(...stageAvgMap.map((m) => m[a] || 0));
    const maxB = Math.max(...stageAvgMap.map((m) => m[b] || 0));
    return maxB - maxA;
  });
}

function drawGroupedBars(canvas, labels, series, baseline) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 960;
  const nRuns = Math.max(series.length, 1);
  const rowH = Math.max(22, 10 + nRuns * 14);
  const showDelta = Boolean(baseline) && series.length > 1;
  const pad = { l: 120, r: showDelta ? 110 : 56, t: 12, b: 12 };
  const cssH = pad.t + pad.b + labels.length * rowH;
  canvas.width = Math.floor(cssW * dpr);
  canvas.height = Math.floor(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  let max = 1e-6;
  for (const s of series) {
    for (const lab of labels) max = Math.max(max, s.stageAvg[lab] || 0);
  }
  const barArea = cssW - pad.l - pad.r;
  const gap = 2;
  const barH = Math.max(4, (rowH - 8 - (nRuns - 1) * gap) / nRuns);

  labels.forEach((lab, i) => {
    const y0 = pad.t + i * rowH;
    ctx.fillStyle = "#9aa890";
    ctx.font = "12px IBM Plex Sans, sans-serif";
    ctx.fillText(lab, 8, y0 + rowH * 0.55);

    series.forEach((s, si) => {
      const v = s.stageAvg[lab] || 0;
      const bw = (v / max) * barArea;
      const y = y0 + 4 + si * (barH + gap);
      ctx.fillStyle = s.color;
      ctx.fillRect(pad.l, y, Math.max(bw, 1), barH);
    });

    if (showDelta) {
      const focus = series.find((s) => s.id === focusId) || series.find((s) => s.id !== baseline.id);
      if (focus && focus.id !== baseline.id) {
        const dv = (focus.stageAvg[lab] || 0) - (baseline.analysis.stageAvg[lab] || 0);
        const pct = baseline.analysis.stageAvg[lab]
          ? (dv / baseline.analysis.stageAvg[lab]) * 100
          : 0;
        ctx.fillStyle = dv > 0.01 ? "#e08a7a" : dv < -0.01 ? "#7bc47f" : "#9aa890";
        ctx.font = "11px IBM Plex Sans, sans-serif";
        const sign = dv > 0 ? "+" : "";
        ctx.fillText(
          `${sign}${dv.toFixed(2)} (${sign}${pct.toFixed(0)}%)`,
          pad.l + barArea + 8,
          y0 + rowH * 0.55,
        );
      }
    } else if (series.length === 1) {
      const v = series[0].stageAvg[lab] || 0;
      const bw = (v / max) * barArea;
      ctx.fillStyle = "#e8eedf";
      ctx.font = "12px IBM Plex Sans, sans-serif";
      ctx.fillText(`${v.toFixed(2)} ms`, pad.l + bw + 8, y0 + rowH * 0.55);
    }
  });
}

function drawHeat(canvas, layerAvg, mode) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 960;
  const nL = layerAvg.length;
  const nS = LAYER_STAGES.length;
  const pad = { l: 56, r: 16, t: 56, b: 24 };
  const cellW = Math.max(18, (cssW - pad.l - pad.r) / Math.max(nS, 1));
  const cellH = Math.max(14, Math.min(28, (360 - pad.t - pad.b) / Math.max(nL, 1)));
  const cssH = pad.t + pad.b + Math.max(nL, 1) * cellH;
  canvas.width = Math.floor(cssW * dpr);
  canvas.height = Math.floor(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  if (!nL) return;

  let absMax = 1e-6;
  for (const row of layerAvg) {
    for (const s of LAYER_STAGES) absMax = Math.max(absMax, Math.abs(row[s] || 0));
  }

  ctx.font = "11px IBM Plex Sans, sans-serif";
  ctx.fillStyle = "#9aa890";
  LAYER_STAGES.forEach((s, j) => {
    ctx.save();
    ctx.translate(pad.l + j * cellW + cellW / 2, pad.t - 10);
    ctx.rotate(-Math.PI / 4);
    ctx.fillText(s, 0, 0);
    ctx.restore();
  });

  for (let i = 0; i < nL; i++) {
    ctx.fillStyle = "#9aa890";
    ctx.fillText(`L${i}`, 8, pad.t + i * cellH + cellH * 0.7);
    for (let j = 0; j < nS; j++) {
      const v = layerAvg[i][LAYER_STAGES[j]] || 0;
      if (mode === "delta") {
        const t = Math.max(-1, Math.min(1, v / absMax));
        if (t >= 0) {
          const r = Math.round(40 + t * 160);
          const g = Math.round(40 + t * 40);
          ctx.fillStyle = `rgb(${r},${g},${g})`;
        } else {
          const g = Math.round(40 + (-t) * 160);
          const r = Math.round(40 + (-t) * 40);
          ctx.fillStyle = `rgb(${r},${g},${r + 20})`;
        }
      } else {
        const t = Math.abs(v) / absMax;
        const g = Math.round(40 + t * 160);
        const r = Math.round(30 + t * 90);
        ctx.fillStyle = `rgb(${r},${g},${r + 20})`;
      }
      ctx.fillRect(pad.l + j * cellW + 1, pad.t + i * cellH + 1, cellW - 2, cellH - 2);
    }
  }
}

function layerDelta(a, b) {
  const n = Math.max(a.length, b.length);
  const out = [];
  for (let i = 0; i < n; i++) {
    const row = {};
    for (const s of LAYER_STAGES) {
      row[s] = (a[i]?.[s] || 0) - (b[i]?.[s] || 0);
    }
    out.push(row);
  }
  return out;
}

function renderStats() {
  if (!runs.length) {
    statsEl.innerHTML = "";
    return;
  }
  const base = getBaseline();
  const cards = runs
    .map((r) => {
      const a = r.analysis;
      const isBase = base && r.id === base.id;
      const isFocus = r.id === focusId;
      let deltaHtml = "";
      if (base && r.id !== base.id) {
        const dMs = a.mean - base.analysis.mean;
        const pctMs = base.analysis.mean ? (dMs / base.analysis.mean) * 100 : 0;
        const dTok = a.tok_s - base.analysis.tok_s;
        const pctTok = base.analysis.tok_s ? (dTok / base.analysis.tok_s) * 100 : 0;
        const signMs = dMs > 0 ? "+" : "";
        const signTok = dTok > 0 ? "+" : "";
        /* tok/s 越高越好；mean ms 越低越好 */
        const clsTok = dTok > 0.01 ? "better" : dTok < -0.01 ? "worse" : "";
        const clsMs = dMs > 0.01 ? "worse" : dMs < -0.01 ? "better" : "";
        deltaHtml = `<span class="delta ${clsTok}">vs 基准 ${signTok}${dTok.toFixed(2)} tok/s (${signTok}${pctTok.toFixed(1)}%)</span>
        <span class="delta muted ${clsMs}">mean ${signMs}${dMs.toFixed(2)} ms (${signMs}${pctMs.toFixed(1)}%)</span>`;
      }
      return `<div class="stat-card${isFocus ? " focus" : ""}${isBase ? " baseline" : ""}" data-id="${r.id}" style="--run:${r.color}">
        <div class="stat-head">
          <span class="swatch"></span>
          <strong title="${r.name}">${shortName(r.name)}</strong>
          ${isBase ? '<span class="tag">基准</span>' : ""}
          ${isFocus && !isBase ? '<span class="tag focus-tag">焦点</span>' : ""}
          <button type="button" class="card-base" data-base="${r.id}">${isBase ? "取消基准" : "设为基准"}</button>
        </div>
        <div class="stat-speed" title="1000 / mean(total_ms)">
          <span class="speed-num">${a.tok_s.toFixed(2)}</span>
          <span class="speed-unit">tok/s</span>
        </div>
        <div class="stat-grid">
          <div><span class="k">tokens</span><span class="v">${a.n}</span></div>
          <div><span class="k">device</span><span class="v small">${a.device}</span></div>
          <div><span class="k">mean ms</span><span class="v">${a.mean.toFixed(2)}</span></div>
          <div><span class="k">p50</span><span class="v">${a.p50.toFixed(2)}</span></div>
          <div><span class="k">p95</span><span class="v">${a.p95.toFixed(2)}</span></div>
          <div><span class="k">max</span><span class="v">${a.max.toFixed(2)}</span></div>
        </div>
        ${deltaHtml}
      </div>`;
    })
    .join("");
  statsEl.innerHTML = cards;
  statsEl.querySelectorAll(".stat-card").forEach((el) => {
    el.addEventListener("click", () => {
      focusId = el.getAttribute("data-id");
      renderCompare();
      syncListUI();
    });
  });
  statsEl.querySelectorAll(".card-base").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const id = btn.getAttribute("data-base");
      if (baselineId === id) {
        baselineId = null;
        renderCompare();
      } else {
        setBaseline(id);
      }
    });
  });
}

function renderLegend() {
  if (runs.length < 2) {
    legendEl.innerHTML = "";
    return;
  }
  legendEl.innerHTML = runs
    .map(
      (r) =>
        `<span class="legend-item"><i style="background:${r.color}"></i>${shortName(r.name)} · <b>${r.analysis.tok_s.toFixed(2)} tok/s</b>${
          r.id === baselineId ? " · 基准" : ""
        }${r.id === focusId ? " · 焦点" : ""}</span>`,
    )
    .join("");
}

function renderCompare() {
  ensureFocus();
  compareBarEl.hidden = runs.length === 0;
  renderStats();
  renderLegend();

  if (!runs.length) {
    drawLines($("chart-total"), []);
    drawGroupedBars($("chart-stages"), [], [], null);
    drawHeat($("chart-heat"), [], "abs");
    deltaHeatBlock.hidden = true;
    setStatus("未选择对比文件");
    syncListUI();
    return;
  }

  const base = getBaseline();
  const focus = getFocusRun();

  drawLines(
    $("chart-total"),
    runs.map((r) => ({
      id: r.id,
      color: r.color,
      values: r.analysis.totals,
    })),
  );

  const labels = stageEntryOrder(runs.map((r) => r.analysis.stageAvg));
  drawGroupedBars(
    $("chart-stages"),
    labels,
    runs.map((r) => ({
      id: r.id,
      color: r.color,
      stageAvg: r.analysis.stageAvg,
    })),
    base,
  );

  const heatRun = base || focus;
  $("heat-hint").textContent = base
    ? `显示基准「${shortName(base.name)}」的绝对耗时；下方 Δ 热力为焦点相对基准`
    : `颜色越亮越慢 · 当前焦点：${shortName(heatRun.name)}`;
  drawHeat($("chart-heat"), heatRun.analysis.layerAvg, "abs");

  if (base && focus && focus.id !== base.id) {
    deltaHeatBlock.hidden = false;
    drawHeat(
      $("chart-heat-delta"),
      layerDelta(focus.analysis.layerAvg, base.analysis.layerAvg),
      "delta",
    );
  } else {
    deltaHeatBlock.hidden = true;
  }

  const names = runs.map((r) => shortName(r.name)).join(" · ");
  setStatus(`对比 ${runs.length} 个 · ${names}`);
  syncListUI();
}

function syncListUI() {
  fileListEl.querySelectorAll("li.file-row").forEach((li) => {
    const name = li.dataset.name;
    const run = runs.find((r) => r.source === "server" && r.name === name);
    const cb = li.querySelector('input[type="checkbox"]');
    const baseBtn = li.querySelector(".btn-base");
    if (cb) cb.checked = Boolean(run);
    li.classList.toggle("in-compare", Boolean(run));
    li.classList.toggle("is-focus", Boolean(run && run.id === focusId));
    li.classList.toggle("is-baseline", Boolean(run && run.id === baselineId));
    if (baseBtn) {
      baseBtn.disabled = !run;
      baseBtn.textContent = run && run.id === baselineId ? "基准✓" : "基准";
      baseBtn.classList.toggle("on", Boolean(run && run.id === baselineId));
    }
  });
}

async function toggleServerFile(name, wantOn) {
  if (wantOn) {
    if (runs.some((r) => r.source === "server" && r.name === name)) {
      focusId = `server:${name}`;
      renderCompare();
      return;
    }
    try {
      const r = await fetch(`/api/profiles/${encodeURIComponent(name)}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const text = await r.text();
      addRun(name, parseJsonl(text), "server", `server:${name}`);
    } catch (e) {
      selectedServer.delete(name);
      setStatus(`加载失败：${e.message}`);
      syncListUI();
    }
  } else {
    removeRun(`server:${name}`);
  }
}

async function loadList() {
  fileListEl.innerHTML = "";
  try {
    const res = await fetch("/api/profiles");
    const data = await res.json();
    if (!data.files?.length) {
      fileListEl.innerHTML = "<li class='meta'>profiles/ 下暂无 jsonl</li>";
      setStatus(`监听目录：${data.dir}`);
      return;
    }
    for (const f of data.files) {
      const li = document.createElement("li");
      li.className = "file-row";
      li.dataset.name = f.name;

      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.title = "加入对比";
      cb.checked = selectedServer.has(f.name);
      cb.addEventListener("change", () => {
        toggleServerFile(f.name, cb.checked);
      });

      const main = document.createElement("button");
      main.type = "button";
      main.className = "file-main";
      main.innerHTML = `<strong>${f.name}</strong><span class="meta">${(f.bytes / 1024).toFixed(1)} KB · ${f.mtime}</span>`;
      main.addEventListener("click", async () => {
        if (!selectedServer.has(f.name)) {
          cb.checked = true;
          await toggleServerFile(f.name, true);
        } else {
          focusId = `server:${f.name}`;
          renderCompare();
        }
      });

      const baseBtn = document.createElement("button");
      baseBtn.type = "button";
      baseBtn.className = "btn-base ghost";
      baseBtn.textContent = "基准";
      baseBtn.disabled = true;
      baseBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const run = runs.find((r) => r.source === "server" && r.name === f.name);
        if (!run) return;
        if (baselineId === run.id) {
          baselineId = null;
          renderCompare();
        } else {
          setBaseline(run.id);
        }
      });

      li.appendChild(cb);
      li.appendChild(main);
      li.appendChild(baseBtn);
      fileListEl.appendChild(li);
    }
    setStatus(`共 ${data.files.length} 个文件 · 已选 ${runs.length}`);
    syncListUI();
  } catch (e) {
    setStatus(`列表失败：${e.message}`);
  }
}

$("btn-refresh").addEventListener("click", loadList);
$("btn-clear").addEventListener("click", () => {
  runs = [];
  baselineId = null;
  focusId = null;
  selectedServer.clear();
  renderCompare();
  syncListUI();
});
$("btn-clear-base").addEventListener("click", () => {
  baselineId = null;
  renderCompare();
});

$("file-input").addEventListener("change", async (ev) => {
  const files = [...(ev.target.files || [])];
  for (const file of files) {
    const text = await file.text();
    const id = `upload:${file.name}:${file.lastModified}`;
    addRun(file.name, parseJsonl(text), "upload", id);
  }
  ev.target.value = "";
});

loadList();
window.addEventListener("resize", () => {
  if (runs.length) renderCompare();
});
