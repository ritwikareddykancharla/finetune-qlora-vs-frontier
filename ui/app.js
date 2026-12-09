/* Static + FastAPI dashboard controller reading real results.json and diffs.json */

const MODEL_ORDER = [
  "base_qwen25_1.5b",
  "qlora_qwen25_1.5b",
  "frontier_llama33_70b",
  "frontier_qwen25_72b",
  "hybrid_qlora_plus_frontier",
];

const MODEL_COLORS = {
  base_qwen25_1.5b: "#8b98ac",
  qlora_qwen25_1.5b: "#3fb950",
  frontier_llama33_70b: "#d29922",
  frontier_qwen25_72b: "#58a6ff",
  hybrid_qlora_plus_frontier: "#a371f7",
};

const SHORT_NAMES = {
  base_qwen25_1.5b: "Base 1.5B",
  qlora_qwen25_1.5b: "QLoRA 1.5B",
  frontier_llama33_70b: "Llama-3.3-70B",
  frontier_qwen25_72b: "Qwen2.5-72B",
  hybrid_qlora_plus_frontier: "Hybrid",
};

let RESULTS = null;
let DIFFS = [];
let SELECTED_TICKET_ID = null;

async function fetchJsonWithFallback(urls) {
  for (const url of urls) {
    try {
      const r = await fetch(url);
      if (r.ok) return await r.json();
    } catch (_) {
      /* try next */
    }
  }
  return null;
}

function pct(v) {
  return v == null ? "—" : `${(v * 100).toFixed(1)}%`;
}

function usd(v, decimals = 4) {
  return v == null ? "—" : `$${Number(v).toFixed(decimals)}`;
}

function effectiveCost1M(m) {
  return m.batched_cost_per_1m_tokens_usd ?? m.cost_per_1m_tokens_usd;
}

function effectiveCost10k(m) {
  return m.batched_cost_per_10k_tickets_usd ?? m.cost_per_10k_tickets_usd;
}

function badgeClass(rate) {
  if (rate >= 0.9) return "badge-ok";
  if (rate >= 0.7) return "badge-warn";
  return "badge-err";
}

function renderKPIs(data) {
  const qlora = data.models.qlora_qwen25_1.5b;
  const q72 = data.models.frontier_qwen25_72b;
  const hyb = data.models.hybrid_qlora_plus_frontier;
  const tr = data.training || {};
  const econ = data.economics || {};

  const speedup = q72 && qlora ? (q72.in_domain.latency_p50_ms / Math.max(qlora.in_domain.latency_p50_ms, 1)).toFixed(1) : "—";
  const costRatio = q72 && qlora ? (effectiveCost10k(q72.in_domain) / Math.max(effectiveCost10k(qlora.in_domain), 0.0001)).toFixed(1) : "—";

  const cards = [
    {
      label: "QLoRA 1.5B In-Domain Exact",
      value: qlora ? pct(qlora.in_domain.exact_match_rate) : "—",
      sub: q72 ? `vs Qwen2.5-72B ${pct(q72.in_domain.exact_match_rate)} | Base 1.5B ${pct(data.models.base_qwen25_1.5b?.in_domain.exact_match_rate)}` : "",
    },
    {
      label: "Hybrid In-Domain / OOD",
      value: hyb ? `${pct(hyb.in_domain.exact_match_rate)} / ${pct(hyb.ood.exact_match_rate)}` : "—",
      sub: qlora ? `QLoRA alone on OOD: ${pct(qlora.ood.exact_match_rate)} (rigidity gap)` : "",
    },
    {
      label: "Latency Speedup (p50)",
      value: `${speedup}x`,
      sub: qlora && q72 ? `${qlora.in_domain.latency_p50_ms} ms vs ${q72.in_domain.latency_p50_ms} ms` : "",
    },
    {
      label: "Cost Reduction (/10k)",
      value: `${costRatio}x`,
      sub: qlora && q72 ? `${usd(effectiveCost10k(qlora.in_domain), 2)} (b=16) vs ${usd(effectiveCost10k(q72.in_domain), 2)}` : "",
    },
    {
      label: "QLoRA GPU Train Cost",
      value: tr.training_cost_usd != null ? usd(tr.training_cost_usd, 4) : "—",
      sub: `${tr.wall_clock_seconds ?? "—"}s on ${data.hardware?.gpu_name ?? "GPU"} | breakeven: ${econ.breakeven_tickets_vs_qwen72b_batched ?? "—"} tickets`,
    },
  ];

  document.getElementById("kpi-strip").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join("");
}

function renderComparisonTable(data) {
  const hw = data.hardware || {};
  document.getElementById("provenance-note").textContent =
    `Measured on ${hw.gpu_name || "Cloud GPU"} (${hw.hf_flavor || "GPU"}, $${hw.gpu_hourly_rate_usd}/hr) + HF Inference Router | Seed ${data.dataset?.seed ?? 20260401} | 100 In-Domain + 20 OOD tickets`;

  const rows = MODEL_ORDER.filter((k) => data.models[k]).map((k) => {
    const m = data.models[k];
    const id = m.in_domain;
    const ood = m.ood;
    const isGpu = k === "base_qwen25_1.5b" || k === "qlora_qwen25_1.5b" || k === "hybrid_qlora_plus_frontier";
    const cost1mNote = isGpu && id.batched_cost_per_1m_tokens_usd != null ? " (b16)" : "";
    return `
      <tr>
        <td>
          <strong style="color:${MODEL_COLORS[k]}">${m.display_name}</strong>
          <div class="muted">${m.prompt_mode}</div>
        </td>
        <td class="num">${Math.round(id.avg_prompt_tokens)}</td>
        <td class="num"><span class="badge ${badgeClass(id.exact_match_rate)}">${pct(id.exact_match_rate)}</span></td>
        <td class="num">${pct(id.json_valid_rate)}</td>
        <td class="num">${pct(id.pii_redaction_pass_rate)}</td>
        <td class="num"><span class="badge ${badgeClass(ood.exact_match_rate)}">${pct(ood.exact_match_rate)}</span></td>
        <td class="num">${id.latency_p50_ms.toFixed(0)} / ${id.latency_p95_ms.toFixed(0)} ms</td>
        <td class="num">${usd(effectiveCost1M(id), 4)}${cost1mNote}</td>
        <td class="num">${usd(effectiveCost10k(id), 3)}</td>
      </tr>`;
  });
  document.getElementById("comparison-tbody").innerHTML = rows.join("");
}

function renderParetoChart(data) {
  const split = document.getElementById("pareto-split").value;
  const xMode = document.getElementById("pareto-x").value;
  const W = 540;
  const H = 270;
  const pad = { l: 52, r: 24, t: 24, b: 42 };

  const pts = MODEL_ORDER.filter((k) => data.models[k]).map((k) => {
    const m = data.models[k][split];
    const xVal = xMode === "cost" ? Math.max(effectiveCost10k(m), 0.01) : Math.max(m.latency_p50_ms, 10);
    return { key: k, name: SHORT_NAMES[k], x: xVal, y: m.exact_match_rate * 100, color: MODEL_COLORS[k] };
  });

  const maxX = Math.max(...pts.map((p) => p.x)) * 1.15;
  const sx = (v) => pad.l + (v / maxX) * (W - pad.l - pad.r);
  const sy = (v) => H - pad.b - (v / 100) * (H - pad.t - pad.b);

  const gridY = [0, 25, 50, 75, 100]
    .map(
      (g) => `
      <line x1="${pad.l}" y1="${sy(g)}" x2="${W - pad.r}" y2="${sy(g)}" stroke="var(--border)" stroke-dasharray="3,3" />
      <text x="${pad.l - 8}" y="${sy(g) + 4}" text-anchor="end" fill="var(--muted)" font-size="11" font-family="var(--mono)">${g}%</text>`
    )
    .join("");

  const dots = pts
    .map((p, i) => {
      const cx = sx(p.x);
      const cy = sy(p.y);
      const lx = cx > W - 120 ? cx - 10 : cx + 10;
      const anchor = cx > W - 120 ? "end" : "start";
      const ly = cy + (i % 2 === 0 ? -10 : 16);
      return `
        <circle cx="${cx}" cy="${cy}" r="7" fill="${p.color}" stroke="var(--surface)" stroke-width="2" />
        <text x="${lx}" y="${ly}" text-anchor="${anchor}" fill="var(--text)" font-size="11" font-family="var(--mono)">${p.name} (${p.y.toFixed(0)}%)</text>`;
    })
    .join("");

  const xLabel = xMode === "cost" ? "Cost per 10k Tickets (USD, lower is better -> left)" : "Latency p50 (ms, lower is better -> left)";
  document.getElementById("pareto-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="270">
      ${gridY}
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="var(--muted)" />
      <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--muted)" />
      ${dots}
      <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="11" font-family="var(--mono)">${xLabel}</text>
    </svg>`;
}

function renderLossAndEconomics(data) {
  const tr = data.training || {};
  const hist = tr.loss_history || [];
  const W = 540;
  const H = 220;
  const pad = { l: 48, r: 20, t: 18, b: 36 };

  document.getElementById("training-meta").textContent =
    `${tr.quantization || "4-bit NF4"} | LoRA r=${tr.lora_r}, alpha=${tr.lora_alpha} | ${tr.train_examples} examples x ${tr.epochs} epochs | final loss=${tr.final_train_loss}`;

  if (hist.length > 1) {
    const maxStep = Math.max(...hist.map((h) => h.step));
    const maxLoss = Math.max(...hist.map((h) => h.loss)) * 1.1;
    const sx = (s) => pad.l + (s / maxStep) * (W - pad.l - pad.r);
    const sy = (l) => H - pad.b - (l / maxLoss) * (H - pad.t - pad.b);
    const poly = hist.map((h) => `${sx(h.step).toFixed(1)},${sy(h.loss).toFixed(1)}`).join(" ");
    const pts = hist
      .map((h) => `<circle cx="${sx(h.step).toFixed(1)}" cy="${sy(h.loss).toFixed(1)}" r="3.5" fill="var(--accent)" />`)
      .join("");
    document.getElementById("loss-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="220">
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="var(--muted)" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--muted)" />
        <polyline fill="none" stroke="var(--accent)" stroke-width="2.5" points="${poly}" />
        ${pts}
        <text x="${pad.l - 6}" y="${pad.t + 6}" text-anchor="end" fill="var(--muted)" font-size="11" font-family="var(--mono)">${maxLoss.toFixed(2)}</text>
        <text x="${pad.l - 6}" y="${H - pad.b}" text-anchor="end" fill="var(--muted)" font-size="11" font-family="var(--mono)">0.00</text>
        <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="11" font-family="var(--mono)">Optimizer Step (1..${maxStep})</text>
      </svg>`;
  } else {
    document.getElementById("loss-chart").innerHTML = `<p class="muted">No training loss history recorded.</p>`;
  }

  const econ = data.economics || {};
  const hw = data.hardware || {};
  const stats = [
    { k: "Train Wall Time", v: `${tr.wall_clock_seconds ?? "—"} s` },
    { k: "Peak Train VRAM", v: `${hw.qlora_train_peak_vram_gb ?? "—"} GB` },
    { k: "Prompt Token Cut", v: `${econ.prompt_token_reduction_factor ?? "—"}x fewer` },
    { k: "Breakeven vs 72B", v: `${econ.breakeven_tickets_vs_qwen72b_batched ?? "—"} tickets` },
  ];
  document.getElementById("economics-grid").innerHTML = stats
    .map((s) => `<div class="mini-stat"><div class="k">${s.k}</div><div class="v">${s.v}</div></div>`)
    .join("");
}

function renderFaultTable(data) {
  const fi = data.fault_injection || {};
  const rows = Object.entries(fi).map(
    ([mode, v]) => `
    <tr>
      <td><code>${mode}</code></td>
      <td class="num">${v.injected_tickets}</td>
      <td class="num">${v.faults_caught_by_guard} / ${v.injected_tickets}</td>
      <td class="num">${v.recovered_valid_json} / ${v.injected_tickets}</td>
      <td class="num">${v.recovered_exact_match} / ${v.injected_tickets}</td>
      <td class="num"><span class="badge ${badgeClass(v.recovery_rate)}">${pct(v.recovery_rate)}</span></td>
    </tr>`
  );
  document.getElementById("fault-tbody").innerHTML = rows.join("");
}

function filteredDiffs() {
  const split = document.getElementById("diff-split").value;
  const mode = document.getElementById("diff-filter").value;
  const q = document.getElementById("diff-search").value.trim().toLowerCase();

  return DIFFS.filter((item) => {
    if (split !== "all" && item.split !== split) return false;
    if (q) {
      const hay = `${item.id} ${item.subject} ${item.ground_truth.policy_code} ${item.ground_truth.queue}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    const qOk = item.models.qlora_qwen25_1.5b?.exact_match;
    const fOk = item.models.frontier_qwen25_72b?.exact_match;
    const bOk = item.models.base_qwen25_1.5b?.exact_match;
    if (mode === "disagree") return !(qOk && fOk && bOk);
    if (mode === "qlora_wins") return qOk && !fOk;
    if (mode === "frontier_wins") return fOk && !qOk;
    return true;
  });
}

function renderTicketList() {
  const items = filteredDiffs();
  const listEl = document.getElementById("ticket-list");
  if (!items.length) {
    listEl.innerHTML = `<div class="ticket-item"><p class="muted">No tickets match the current filter.</p></div>`;
    return;
  }
  if (!SELECTED_TICKET_ID || !items.some((i) => i.id === SELECTED_TICKET_ID)) {
    SELECTED_TICKET_ID = items[0].id;
  }
  listEl.innerHTML = items
    .map((item) => {
      const qOk = item.models.qlora_qwen25_1.5b?.exact_match;
      const fOk = item.models.frontier_qwen25_72b?.exact_match;
      const active = item.id === SELECTED_TICKET_ID ? "active" : "";
      return `
        <div class="ticket-item ${active}" data-id="${item.id}">
          <div class="ticket-item-top">
            <span><strong>${item.id}</strong> (${item.ground_truth.policy_code})</span>
            <span>
              <span class="badge ${qOk ? "badge-ok" : "badge-err"}">Q:${qOk ? "OK" : "X"}</span>
              <span class="badge ${fOk ? "badge-ok" : "badge-err"}">F:${fOk ? "OK" : "X"}</span>
            </span>
          </div>
          <div class="ticket-item-subj">${item.subject}</div>
        </div>`;
    })
    .join("");

  listEl.querySelectorAll(".ticket-item").forEach((el) => {
    el.addEventListener("click", () => {
      SELECTED_TICKET_ID = el.dataset.id;
      renderTicketList();
      renderTicketDetail();
    });
  });
  renderTicketDetail();
}

function renderTicketDetail() {
  const item = DIFFS.find((d) => d.id === SELECTED_TICKET_ID);
  const el = document.getElementById("ticket-detail");
  if (!item) return;

  const gt = item.ground_truth;
  const addendumHtml = item.runtime_addendum
    ? `<p style="margin:8px 0;color:var(--amber);font-size:12px;"><strong>Runtime Policy Addendum (OOD):</strong> ${item.runtime_addendum}</p>`
    : "";

  const cards = MODEL_ORDER.filter((k) => item.models[k])
    .map((k) => {
      const m = item.models[k];
      const badge = m.exact_match ? "badge-ok" : "badge-err";
      const label = m.exact_match ? "EXACT MATCH" : m.parse_error || "MISMATCH";
      const fb = m.fallback_triggered ? `<span class="badge badge-info">fallback: ${m.fallback_reason}</span>` : "";
      return `
        <div class="pred-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
            <strong style="color:${MODEL_COLORS[k]};font-size:12px;">${SHORT_NAMES[k]}</strong>
            <span class="badge ${badge}">${label}</span>
          </div>
          <div class="muted" style="font-family:var(--mono);font-size:11px;margin-top:4px;">
            ${m.latency_ms}ms | ${m.prompt_tokens} in / ${m.completion_tokens} out ${fb}
          </div>
          <pre>${escapeHtml(m.raw_output || "(empty)")}</pre>
        </div>`;
    })
    .join("");

  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong>${item.id} — ${item.subject}</strong>
      <span class="badge badge-info">${item.split.toUpperCase()} | ${item.region}/${item.tier} | ${item.category}</span>
    </div>
    ${addendumHtml}
    <div style="margin-top:8px;padding:10px;background:var(--surface);border:1px solid var(--border);border-radius:6px;font-family:var(--mono);font-size:12px;">
      <strong>Ground Truth:</strong> queue=<code>${gt.queue}</code> | sev=<code>${gt.severity}</code> | sla=<code>${gt.sla_hours}h</code> | esc=<code>${gt.requires_escalation}</code> | policy=<code>${gt.policy_code}</code>
    </div>
    <div class="model-pred-grid">${cards}</div>`;
}

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

async function init() {
  const toggle = document.getElementById("theme-toggle");
  toggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    toggle.textContent = next === "dark" ? "Light Theme" : "Dark Theme";
  });

  // Fallback static path for architecture SVG when opened without FastAPI
  const archImg = document.getElementById("arch-img");
  archImg.onerror = () => {
    if (!archImg.src.includes("../doc/architecture.svg")) {
      archImg.src = "../doc/architecture.svg";
    }
  };

  RESULTS = await fetchJsonWithFallback(["/api/results", "data/results.json"]);
  DIFFS = (await fetchJsonWithFallback(["data/diffs.json"])) || [];

  if (!RESULTS || !RESULTS.models) {
    document.getElementById("provenance-note").textContent = "Benchmark results not yet generated.";
    return;
  }

  renderKPIs(RESULTS);
  renderComparisonTable(RESULTS);
  renderParetoChart(RESULTS);
  renderLossAndEconomics(RESULTS);
  renderFaultTable(RESULTS);
  renderTicketList();

  document.getElementById("pareto-split").addEventListener("change", () => renderParetoChart(RESULTS));
  document.getElementById("pareto-x").addEventListener("change", () => renderParetoChart(RESULTS));
  document.getElementById("diff-split").addEventListener("change", renderTicketList);
  document.getElementById("diff-filter").addEventListener("change", renderTicketList);
  document.getElementById("diff-search").addEventListener("input", renderTicketList);
}

init();
