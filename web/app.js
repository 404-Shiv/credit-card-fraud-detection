const PRIMARY_V_FIELDS = new Set(["V14", "V17", "V12", "V10", "V4", "V11"]);

const state = {
  metrics: null,
  presets: null,
  health: null,
  history: [],
  historyIdx: -1,
};

function timestampNow() {
  return new Date().toTimeString().slice(0, 8);
}

function appendLog(text, level = "info") {
  const logEl = document.getElementById("terminal-log");
  if (!logEl) return;
  const line = document.createElement("div");
  line.className = `log-line ${level}`;
  line.textContent = `[${timestampNow()}] ${text}`;
  logEl.appendChild(line);
  logEl.scrollTop = logEl.scrollHeight;
}

function buildExtraVInputs() {
  const container = document.getElementById("extra-v-fields");
  for (let i = 1; i <= 28; i += 1) {
    const name = `V${i}`;
    if (PRIMARY_V_FIELDS.has(name)) continue;
    const label = document.createElement("label");
    label.innerHTML = `${name} <input type="number" step="0.01" name="${name}" value="0" required />`;
    container.appendChild(label);
  }
}

function getFormPayload() {
  const form = document.getElementById("tx-form");
  const data = new FormData(form);
  const payload = {};
  for (const [key, value] of data.entries()) {
    payload[key] = Number(value);
  }
  return payload;
}

function applyPreset(preset) {
  if (!preset) return;
  const form = document.getElementById("tx-form");
  Object.entries(preset).forEach(([key, value]) => {
    const input = form.elements.namedItem(key);
    if (input) {
      input.value = Number(value).toFixed(4);
    }
  });
}

function resetNeutral() {
  const form = document.getElementById("tx-form");
  Array.from(form.elements).forEach((el) => {
    if (!el.name) return;
    if (el.name === "Time") el.value = "43200";
    else if (el.name === "Amount") el.value = "84.50";
    else el.value = "0";
  });
  appendLog("$ reset --neutral -> Time=43200 Amount=84.50 V1..V28=0", "muted");
}

function updateSweepPreview(threshold) {
  const preview = document.getElementById("sweep-preview");
  document.getElementById("threshold-display").textContent = Number(threshold).toFixed(3);
  document.getElementById("prob-threshold-marker").style.left = `${Math.min(99, Math.max(1, threshold * 100))}%`;

  const sweep = state.metrics?.threshold_sweep;
  if (!sweep || !sweep.length) return;

  let nearest = sweep[0];
  let bestDiff = Math.abs(nearest.threshold - threshold);
  for (const row of sweep) {
    const diff = Math.abs(row.threshold - threshold);
    if (diff < bestDiff) {
      bestDiff = diff;
      nearest = row;
    }
  }
  preview.textContent = `CV_PREC: ${(nearest.precision * 100).toFixed(1)}% | CV_REC: ${(nearest.recall * 100).toFixed(1)}%`;
}

function renderAsciiBar(prob) {
  const width = 20;
  const filled = Math.round(Math.min(1, Math.max(0, prob)) * width);
  const bar = "#".repeat(filled) + "-".repeat(width - filled);
  return `[${bar}] ${(prob * 100).toFixed(2)}%`;
}

function renderPrediction(result) {
  const badge = document.getElementById("risk-badge");
  const verdict = document.getElementById("verdict-text");
  const probVal = document.getElementById("prob-value");
  const probBar = document.getElementById("prob-bar");
  const asciiMeter = document.getElementById("ascii-meter");
  const driversList = document.getElementById("drivers-list");

  const pct = (result.fraud_probability * 100).toFixed(2);
  probVal.textContent = `${pct}%`;
  probBar.style.width = `${Math.min(100, Math.max(1, result.fraud_probability * 100))}%`;
  asciiMeter.textContent = renderAsciiBar(result.fraud_probability);

  const tierLower = result.risk_tier.toLowerCase();
  badge.className = `risk-badge ${tierLower}`;
  badge.textContent = `[${result.risk_tier} RISK]`;
  verdict.textContent = result.is_fraud
    ? `FLAGGED AS FRAUD (thresh=${result.threshold_used})`
    : `APPROVED / LEGITIMATE (thresh=${result.threshold_used})`;

  driversList.innerHTML = "";
  result.top_risk_factors.forEach((driver) => {
    const li = document.createElement("li");
    const sign = driver.z_score >= 0 ? "+" : "";
    li.innerHTML = `
      <span><strong>${driver.feature}</strong>=${driver.value}</span>
      <span>z=${sign}${driver.z_score} | imp=${driver.impact_score.toFixed(3)}</span>
    `;
    driversList.appendChild(li);
  });

  const topDriver = result.top_risk_factors[0];
  const topNote = topDriver ? `${topDriver.feature}(z=${topDriver.z_score})` : "none";
  appendLog(
    `${result.is_fraud ? "[ALERT]" : "[OK]"} verdict=${result.is_fraud ? "FRAUD" : "LEGIT"} prob=${pct}% tier=${result.risk_tier} top=${topNote}`,
    result.is_fraud ? "danger" : "accent"
  );
}

async function scoreCurrentTransaction(logCommand = true) {
  const payload = getFormPayload();
  const threshold = Number(document.getElementById("threshold-slider").value);
  if (logCommand) {
    appendLog(`$ score --amount=${payload.Amount} --threshold=${threshold.toFixed(3)}`, "cmd");
  }
  const res = await fetch(`/api/predict?threshold=${encodeURIComponent(threshold)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json();
    appendLog(`[ERR] ${err.detail || "Failed to score transaction"}`, "danger");
    return;
  }
  const result = await res.json();
  renderPrediction(result);
}

function renderSvgCurve(svgId, points, xKey, yKey, color) {
  const svg = document.getElementById(svgId);
  const w = 300;
  const h = 220;
  const pad = 30;
  const plotW = w - pad * 2;
  const plotH = h - pad * 2;

  const coords = points
    .map((pt) => {
      const x = pad + pt[xKey] * plotW;
      const y = h - pad - pt[yKey] * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  svg.innerHTML = `
    <line x1="${pad}" y1="${pad}" x2="${w - pad}" y2="${pad}" stroke="#262626" stroke-dasharray="3,3" stroke-width="1" />
    <line x1="${pad}" y1="${h / 2}" x2="${w - pad}" y2="${h / 2}" stroke="#262626" stroke-dasharray="3,3" stroke-width="1" />
    <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#525252" stroke-width="1" />
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#525252" stroke-width="1" />
    <polyline fill="none" stroke="${color}" stroke-width="2.2" points="${coords}" />
    <text x="${pad}" y="${h - 10}" fill="#a3a3a3" font-size="10">0.0</text>
    <text x="${w - pad - 18}" y="${h - 10}" fill="#a3a3a3" font-size="10">1.0</text>
    <text x="6" y="${pad + 6}" fill="#a3a3a3" font-size="10">1.0</text>
  `;
}

function renderMetrics(metrics) {
  state.metrics = metrics;
  state.presets = metrics.sample_presets;

  const tm = metrics.test_metrics;
  document.getElementById("kpi-pr-auc").textContent = tm.pr_auc.toFixed(4);
  document.getElementById("kpi-roc-auc").textContent = tm.roc_auc.toFixed(4);
  document.getElementById("kpi-prec-rec").textContent = `${(tm.precision * 100).toFixed(1)}% / ${(tm.recall * 100).toFixed(1)}%`;
  document.getElementById("kpi-f1-note").textContent = `F1: ${tm.f1.toFixed(3)} @ thresh=${metrics.tuned_threshold}`;
  document.getElementById("kpi-fraud-rate").textContent = `${(metrics.dataset.fraud_rate * 100).toFixed(2)}%`;
  document.getElementById("kpi-rows-note").textContent = `${metrics.dataset.total_rows.toLocaleString()} rows (${metrics.dataset.fraud_rows} fraud)`;

  const slider = document.getElementById("threshold-slider");
  slider.value = metrics.tuned_threshold;
  updateSweepPreview(metrics.tuned_threshold);

  const tbody = document.querySelector("#benchmark-table tbody");
  tbody.innerHTML = "";
  Object.entries(metrics.cv_comparison).forEach(([name, stats]) => {
    const tr = document.createElement("tr");
    if (name === metrics.selected_model) tr.className = "selected-row";
    tr.innerHTML = `
      <td><strong>${name}</strong>${name === metrics.selected_model ? " *" : ""}</td>
      <td>${stats.pr_auc.toFixed(4)}</td>
      <td>${stats.roc_auc.toFixed(4)}</td>
      <td>${(stats.precision * 100).toFixed(1)}%</td>
      <td>${(stats.recall * 100).toFixed(1)}%</td>
      <td>${stats.f1.toFixed(3)}</td>
    `;
    tbody.appendChild(tr);
  });

  const cm = tm.confusion_matrix;
  document.getElementById("cm-tn").textContent = cm.tn.toLocaleString();
  document.getElementById("cm-fp").textContent = cm.fp.toLocaleString();
  document.getElementById("cm-fn").textContent = cm.fn.toLocaleString();
  document.getElementById("cm-tp").textContent = cm.tp.toLocaleString();

  renderSvgCurve("pr-chart", metrics.curves.pr_curve, "recall", "precision", "#ffffff");
  renderSvgCurve("roc-chart", metrics.curves.roc_curve, "fpr", "tpr", "#d4d4d4");

  const impContainer = document.getElementById("importance-bars");
  impContainer.innerHTML = "";
  const maxImp = Math.max(...metrics.feature_importances.map((f) => f.importance), 0.001);
  metrics.feature_importances.slice(0, 8).forEach((item) => {
    const row = document.createElement("div");
    row.className = "imp-row";
    const pct = (item.importance / maxImp) * 100;
    row.innerHTML = `
      <span>${item.feature}</span>
      <div class="imp-track"><div class="imp-fill" style="width: ${pct.toFixed(1)}%"></div></div>
      <span>${(item.importance * 100).toFixed(1)}%</span>
    `;
    impContainer.appendChild(row);
  });
}

function downloadSampleBatchCsv() {
  const headers = ["Time", ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`), "Amount"];
  const rows = [headers.join(",")];
  const legit = state.presets?.legit_sample;
  const fraud = state.presets?.fraud_sample;

  for (let i = 0; i < 40; i += 1) {
    const base = i % 10 === 0 && fraud ? fraud : legit || {};
    const line = headers.map((col) => {
      const val = Number(base[col] ?? 0);
      const jitter = col === "Time" ? i * 120 : col === "Amount" ? Math.max(0.5, val * (0.9 + (i % 3) * 0.1)) : val + ((i % 5) - 2) * 0.08;
      return jitter.toFixed(4);
    });
    rows.push(line.join(","));
  }

  const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "sample_transactions_batch.csv";
  link.click();
  URL.revokeObjectURL(url);
  appendLog("$ gen_sample --rows=40 > sample_transactions_batch.csv [DONE]", "accent");
}

async function handleBatchUpload(event) {
  event.preventDefault();
  const fileInput = document.getElementById("batch-file");
  if (!fileInput.files.length) return;

  const file = fileInput.files[0];
  const threshold = Number(document.getElementById("threshold-slider").value);
  appendLog(`$ scan --batch="${file.name}" --threshold=${threshold.toFixed(3)}`, "cmd");

  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`/api/predict/batch?threshold=${encodeURIComponent(threshold)}`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json();
    appendLog(`[ERR] ${err.detail || "Batch prediction failed"}`, "danger");
    return;
  }

  const data = await res.json();
  appendLog(
    `[BATCH_OK] scanned=${data.summary.total_transactions} flagged=${data.summary.flagged_count} exposure=$${data.summary.total_flagged_amount.toFixed(2)}`,
    data.summary.flagged_count > 0 ? "warn" : "accent"
  );

  const summaryEl = document.getElementById("batch-summary");
  summaryEl.classList.remove("hidden");
  summaryEl.innerHTML = `
    <div class="batch-stat"><span>SCANNED</span><strong>${data.summary.total_transactions}</strong></div>
    <div class="batch-stat"><span>FLAGGED_FRAUD</span><strong>${data.summary.flagged_count} (${(data.summary.flagged_rate * 100).toFixed(2)}%)</strong></div>
    <div class="batch-stat"><span>HIGH / MED / LOW</span><strong>${data.summary.high_risk_count} / ${data.summary.medium_risk_count} / ${data.summary.low_risk_count}</strong></div>
    <div class="batch-stat"><span>FLAGGED_EXPOSURE</span><strong>$${data.summary.total_flagged_amount.toLocaleString()}</strong></div>
  `;

  const wrap = document.getElementById("batch-table-wrap");
  const tbody = document.querySelector("#batch-table tbody");
  tbody.innerHTML = "";
  wrap.classList.remove("hidden");

  data.predictions.slice(0, 50).forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>#${row.row_index}</td>
      <td>${row.Time}</td>
      <td>$${row.Amount.toFixed(2)}</td>
      <td>${(row.fraud_probability * 100).toFixed(2)}%</td>
      <td><span class="risk-badge ${row.risk_tier.toLowerCase()}">${row.risk_tier}</span></td>
      <td>${row.is_fraud ? "FLAGGED" : "APPROVED"}</td>
    `;
    tbody.appendChild(tr);
  });
}

async function runCliCommand(rawCmd) {
  const cmd = rawCmd.trim();
  if (!cmd) return;
  state.history.unshift(cmd);
  state.historyIdx = -1;

  const lower = cmd.toLowerCase();
  if (lower === "clear") {
    document.getElementById("terminal-log").innerHTML = "";
    return;
  }

  appendLog(`$ ${cmd}`, "cmd");

  if (lower === "help") {
    appendLog("Available commands: help | status | metrics | preset legit | preset fraud | threshold <0.05..0.95> | score | reset | clear", "accent");
    return;
  }

  if (lower === "status" || lower === "health") {
    const res = await fetch("/api/health");
    const h = await res.json();
    appendLog(`status=${h.status} model=${h.model_name || "none"} default_threshold=${h.default_threshold ?? "n/a"}`, "info");
    return;
  }

  if (lower === "metrics") {
    if (!state.metrics) {
      appendLog("[WARN] metrics not loaded", "warn");
      return;
    }
    const tm = state.metrics.test_metrics;
    appendLog(
      `model=${state.metrics.selected_model} PR-AUC=${tm.pr_auc} ROC-AUC=${tm.roc_auc} Prec=${(tm.precision * 100).toFixed(1)}% Rec=${(tm.recall * 100).toFixed(1)}% F1=${tm.f1}`,
      "accent"
    );
    return;
  }

  if (lower === "preset legit") {
    applyPreset(state.presets?.legit_sample);
    await scoreCurrentTransaction(false);
    return;
  }

  if (lower === "preset fraud") {
    applyPreset(state.presets?.fraud_sample);
    await scoreCurrentTransaction(false);
    return;
  }

  if (lower === "reset") {
    resetNeutral();
    return;
  }

  if (lower === "score") {
    await scoreCurrentTransaction(false);
    return;
  }

  if (lower.startsWith("threshold ")) {
    const val = Number(lower.split(/\s+/)[1]);
    if (Number.isNaN(val) || val < 0.05 || val > 0.95) {
      appendLog("[ERR] usage: threshold <0.05..0.95>", "danger");
      return;
    }
    const slider = document.getElementById("threshold-slider");
    slider.value = val.toFixed(3);
    updateSweepPreview(val);
    appendLog(`[OK] decision threshold updated to ${val.toFixed(3)}`, "accent");
    await scoreCurrentTransaction(false);
    return;
  }

  appendLog(`[ERR] unknown command '${cmd}'. Type 'help' for options.`, "warn");
}

async function init() {
  buildExtraVInputs();
  appendLog("booting fraud-console v1.0 ... connecting to FastAPI risk engine", "muted");

  try {
    const healthRes = await fetch("/api/health");
    const health = await healthRes.json();
    state.health = health;

    const healthPill = document.getElementById("health-pill");
    const modelPill = document.getElementById("model-pill");

    if (health.model_loaded) {
      healthPill.textContent = "[CONN: ONLINE]";
      modelPill.textContent = `[MODEL: ${health.model_name}]`;
      appendLog(`[READY] connected -> model=${health.model_name} threshold=${health.default_threshold}`, "accent");
    } else {
      healthPill.classList.add("err");
      healthPill.textContent = "[CONN: NO_MODEL]";
      appendLog("[WARN] model artifact missing. Run 'python -m src.train' first.", "warn");
    }

    const metricsRes = await fetch("/api/metrics");
    if (metricsRes.ok) {
      const metrics = await metricsRes.json();
      renderMetrics(metrics);
      appendLog(
        `[METRICS] holdout PR-AUC=${metrics.test_metrics.pr_auc} ROC-AUC=${metrics.test_metrics.roc_auc} rows=${metrics.dataset.total_rows}`,
        "info"
      );
      if (metrics.sample_presets?.legit_sample) {
        applyPreset(metrics.sample_presets.legit_sample);
        await scoreCurrentTransaction(true);
      }
    }
  } catch (err) {
    const healthPill = document.getElementById("health-pill");
    healthPill.classList.add("err");
    healthPill.textContent = "[CONN: OFFLINE]";
    appendLog("[ERR] failed to reach /api/health", "danger");
  }

  document.getElementById("threshold-slider").addEventListener("input", (e) => {
    updateSweepPreview(Number(e.target.value));
  });

  document.getElementById("cli-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("cli-input");
    const cmd = input.value;
    input.value = "";
    await runCliCommand(cmd);
  });

  document.getElementById("cli-input").addEventListener("keydown", (e) => {
    if (e.key === "ArrowUp" && state.history.length) {
      e.preventDefault();
      state.historyIdx = Math.min(state.history.length - 1, state.historyIdx + 1);
      e.target.value = state.history[state.historyIdx];
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      state.historyIdx = Math.max(-1, state.historyIdx - 1);
      e.target.value = state.historyIdx === -1 ? "" : state.history[state.historyIdx];
    }
  });

  document.querySelectorAll(".cmd-chip").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await runCliCommand(btn.dataset.cmd);
    });
  });

  document.getElementById("btn-panel-legit").addEventListener("click", async () => {
    await runCliCommand("preset legit");
  });

  document.getElementById("btn-panel-fraud").addEventListener("click", async () => {
    await runCliCommand("preset fraud");
  });

  document.getElementById("btn-reset-form").addEventListener("click", resetNeutral);

  document.getElementById("tx-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await scoreCurrentTransaction(true);
  });

  document.getElementById("btn-download-sample").addEventListener("click", downloadSampleBatchCsv);
  document.getElementById("batch-form").addEventListener("submit", handleBatchUpload);
}

init();
