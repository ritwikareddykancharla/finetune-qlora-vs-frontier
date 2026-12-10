/* Static CloudFront & FastAPI Dashboard Controller
 * 100% grounded in real ./data/results.json and ./data/diffs.json measurements.
 */

"use strict";

const MODEL_ORDER = [
  "base_qwen25_1.5b",
  "qlora_qwen25_1.5b",
  "frontier_llama33_70b",
  "frontier_qwen25_72b",
  "hybrid_qlora_plus_frontier",
];

const MODEL_COLORS = {
  "base_qwen25_1.5b": "#8b98ac",
  "qlora_qwen25_1.5b": "#3fb950",
  "frontier_llama33_70b": "#e3b341",
  "frontier_qwen25_72b": "#58a6ff",
  "hybrid_qlora_plus_frontier": "#a371f7",
};

const SHORT_NAMES = {
  "base_qwen25_1.5b": "Base 1.5B",
  "qlora_qwen25_1.5b": "QLoRA 1.5B",
  "frontier_llama33_70b": "Llama-3.3-70B",
  "frontier_qwen25_72b": "Qwen2.5-72B",
  "hybrid_qlora_plus_frontier": "Hybrid Router",
};

const STRUCTURED_FIELDS = [
  "queue",
  "policy_code",
  "severity",
  "sla_hours",
  "requires_escalation",
];

let RESULTS = null;
let DIFFS = [];
let SELECTED_TICKET_ID = null;

// Flow animation state
const FLOW_STATE = {
  scenario: "id_fast",
  playing: true,
  progress: 0,
  rafId: null,
  lastTs: 0,
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function pct(v, digits = 1) {
  return v == null ? "—" : `${(v * 100).toFixed(digits)}%`;
}

function usd(v, digits = 3) {
  return v == null ? "—" : `$${Number(v).toFixed(digits)}`;
}

function fmtInt(n) {
  return Math.round(Number(n)).toLocaleString("en-US");
}

function wilsonCI(rate, n, z = 1.959963984540054) {
  if (!n || rate == null) return [0, 0];
  const p = Math.min(1, Math.max(0, rate));
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

function badgeClass(rate) {
  if (rate >= 0.88) return "badge-ok";
  if (rate >= 0.7) return "badge-warn";
  return "badge-err";
}

async function fetchStaticJson(path) {
  const res = await fetch(path, { cache: "no-cache" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${path}`);
  }
  return await res.json();
}

/* ---------- Theme Persistence ---------- */
function initTheme() {
  const toggle = document.getElementById("theme-toggle");
  let saved = null;
  try {
    saved = window.localStorage.getItem("qlora-bench-theme");
  } catch (_) {
    saved = null;
  }
  const prefersLight =
    window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
  const initial = saved || (prefersLight ? "light" : "dark");
  applyTheme(initial, toggle);

  toggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const next = cur === "dark" ? "light" : "dark";
    applyTheme(next, toggle);
    try {
      window.localStorage.setItem("qlora-bench-theme", next);
    } catch (_) {
      /* ignore storage errors */
    }
  });
}

function applyTheme(theme, toggleBtn) {
  document.documentElement.setAttribute("data-theme", theme);
  toggleBtn.textContent = theme === "dark" ? "Light Theme" : "Dark Theme";
}

/* ---------- Executive Brief & Animated KPI Cards ---------- */
function renderHeroAndKPIs(data) {
  const tr = data.training || {};
  const hw = data.hardware || {};
  const econ = data.economics || {};
  const base = data.models["base_qwen25_1.5b"];
  const qlora = data.models["qlora_qwen25_1.5b"];
  const q72 = data.models["frontier_qwen25_72b"];
  const l70 = data.models["frontier_llama33_70b"];
  const hyb = data.models["hybrid_qlora_plus_frontier"];

  const trainableM = tr.trainable_params ? (tr.trainable_params / 1e6).toFixed(1) : "36.9";
  document.getElementById("hero-subtitle").textContent =
    `${tr.base_model || "Qwen/Qwen2.5-1.5B-Instruct"} (${tr.quantization || "4-bit NF4"}, r=${tr.lora_r}, alpha=${tr.lora_alpha}, ${trainableM}M trainable params) vs. Prompted Qwen2.5-72B & Llama-3.3-70B — 100 In-Domain + 20 Explicit Runtime-Override OOD Tickets`;

  document.getElementById("verdict-provenance").textContent =
    `${hw.gpu_name || "NVIDIA A10G"} (${hw.gpu_vram_total_gb} GB, $${hw.gpu_hourly_rate_usd}/hr) + HF Inference Router · Seed ${data.dataset?.seed ?? 20260401}`;

  if (tr.adapter_repo) {
    document.getElementById("hub-adapter-link").href = `https://huggingface.co/${tr.adapter_repo}`;
  }
  if (tr.dataset_repo) {
    document.getElementById("hub-dataset-link").href = `https://huggingface.co/datasets/${tr.dataset_repo}`;
  }
  if (data.hf_job_id) {
    document.getElementById("hub-job-link").href = `https://huggingface.co/jobs/ritwika96/${data.hf_job_id}`;
  }

  const qIdCI = wilsonCI(qlora.in_domain.exact_match_rate, qlora.in_domain.count);
  const qOodCI = wilsonCI(qlora.ood.exact_match_rate, qlora.ood.count);
  const costRatio72 = (
    q72.in_domain.cost_per_10k_tickets_usd /
    Math.max(qlora.in_domain.batched_cost_per_10k_tickets_usd, 0.0001)
  ).toFixed(1);
  const costRatio70 = (
    l70.in_domain.cost_per_10k_tickets_usd /
    Math.max(qlora.in_domain.batched_cost_per_10k_tickets_usd, 0.0001)
  ).toFixed(1);

  const cards = [
    {
      label: "In-Domain Exact (n=100)",
      accent: "var(--accent)",
      countTo: qlora.in_domain.exact_match_rate * 100,
      prefix: `${(base.in_domain.exact_match_rate * 100).toFixed(0)}% → `,
      suffix: "%",
      decimals: 0,
      sub: `95% CI [${(qIdCI[0] * 100).toFixed(1)}%, ${(qIdCI[1] * 100).toFixed(1)}%] · Matches 72B (${pct(q72.in_domain.exact_match_rate, 0)}, p=1.00) · Llama-70B ${pct(l70.in_domain.exact_match_rate, 0)}`,
    },
    {
      label: "OOD Rigidity Gap → Hybrid",
      accent: "var(--amber)",
      countTo: hyb.ood.exact_match_rate * 100,
      prefix: `${(qlora.ood.exact_match_rate * 100).toFixed(0)}% → `,
      suffix: "%",
      decimals: 0,
      sub: `QLoRA OOD CI [${(qOodCI[0] * 100).toFixed(1)}%, ${(qOodCI[1] * 100).toFixed(1)}%] (p=0.0039) · Hybrid routes explicit addenda to 72B`,
    },
    {
      label: "Marginal Cost Cut (/10k ID)",
      accent: "var(--blue)",
      countTo: Number(costRatio72),
      prefix: "",
      suffix: `x–${costRatio70}x`,
      decimals: 1,
      sub: `$0.562 (b=16 sat.) to $5.563 (b=1) vs $6.854 (72B) / $11.243 (70B) · ${econ.prompt_token_reduction_factor}x shorter prompt`,
    },
    {
      label: "Real A10G Train Cost",
      accent: "var(--violet)",
      countTo: tr.training_cost_usd,
      prefix: "$",
      suffix: "",
      decimals: 4,
      sub: `${tr.wall_clock_seconds}s · ${hw.qlora_train_peak_vram_gb} GB VRAM · Marginal payback: ${econ.breakeven_tickets_vs_qwen72b_batched} tickets (b=16) · Fixed GPU wins >1,459/hr`,
    },
  ];

  const strip = document.getElementById("kpi-strip");
  strip.innerHTML = cards
    .map(
      (c, idx) => `
      <div class="kpi-card" style="--kpi-accent:${c.accent}">
        <div class="kpi-label">${escapeHtml(c.label)}</div>
        <div class="kpi-value" id="kpi-val-${idx}">${escapeHtml(c.prefix)}${Number(c.countTo).toFixed(c.decimals)}${escapeHtml(c.suffix)}</div>
        <div class="kpi-sub">${escapeHtml(c.sub)}</div>
      </div>`
    )
    .join("");

  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!reducedMotion) {
    cards.forEach((c, idx) => {
      const el = document.getElementById(`kpi-val-${idx}`);
      if (!el) return;
      const start = performance.now();
      const duration = 680 + idx * 90;
      const step = (now) => {
        const t = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - t, 3);
        const cur = c.countTo * eased;
        el.textContent = `${c.prefix}${cur.toFixed(c.decimals)}${c.suffix}`;
        if (t < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }
}

/* ---------- Bespoke Interactive Animated SVG Routing Flow ---------- */
const FLOW_SCENARIOS = {
  id_fast: {
    title: "In-Domain SLA Ticket → QLoRA 1.5B Fast Path",
    color: "#3fb950",
    activePath: "path-id-fast",
    ticketBadge: "TST-0031 · POL-VIP-10 · EU/Enterprise",
    steps: [
      "1. Ticket enters Stage 1 OOD Marker Gate (<0.2 ms): no [RUNTIME POLICY ADDENDUM] detected.",
      "2. Compact prompt (274.0 avg tokens — 6.6x smaller than 72B's 1,809) sent to merged bf16 QLoRA 1.5B.",
      "3. RoutingValidator confirms strict raw JSON, closed enums, and zero raw PII leakage.",
      "4. Routed at $0.000056/ticket (b=16 saturated) with 100% queue & policy_code accuracy (88% full exact).",
    ],
    metrics: [
      { k: "Prompt Tokens", v: "274.0 (6.6x less)" },
      { k: "Cost / Ticket (b=16)", v: "$0.0000562" },
      { k: "ID Exact (n=100)", v: "88.0% (100% queue)" },
      { k: "Real ID Traffic", v: "100 / 100 routed" },
    ],
    ghostNote: "On TST-0031 (POL-VIP-10), QLoRA 1.5B nails the VIP override while Qwen2.5-72B misroutes to support-l2.",
  },
  ood_escape: {
    title: "Unseen Runtime Policy Addendum (OOD) → Escape Hatch to 72B",
    color: "#e3b341",
    activePath: "path-ood-escape",
    ticketBadge: "OOD-0014 · [RUNTIME POLICY ADDENDUM: POL-DR-TEST-16]",
    steps: [
      "1. Ticket carries inline [RUNTIME POLICY ADDENDUM] introducing unseen queue chaos-ops & 72h SLA.",
      "2. Stage 1 OOD Gate flags marker in <0.2 ms and bypasses QLoRA (QLoRA alone collapses to 55.0%, snapping SLA to 4h or reverting to POL-OUTAGE-04).",
      "3. Forwarded to prompted Qwen2.5-72B (1,885.5 avg tokens, $0.000713/ticket) which obeys inline instructions at 100.0%.",
      "4. Note: Marker routing solves explicit addenda by construction; unlabeled drift in production still needs confidence/canary checks.",
    ],
    metrics: [
      { k: "QLoRA Alone (OOD)", v: "55.0% (9/20 miss)" },
      { k: "Hybrid Escape (OOD)", v: "100.0% (20/20)" },
      { k: "72B OOD Cost", v: "$0.000713 / ticket" },
      { k: "McNemar OOD p-val", v: "p = 0.0039" },
    ],
    ghostNote: "Fine-tuning over-specialized QLoRA to its 12 static policies: 5/9 OOD errors snapped 8h/6h SLAs back to 4h, and 4/9 reverted to memorized queues.",
  },
  loss_upgrade: {
    title: "Run 1 → Run 2 Training Upgrade (+66 pp: 22% → 88%)",
    color: "#a371f7",
    activePath: "path-id-fast",
    ticketBadge: "A10G Job 6b18f935 · 600 train × 6 epochs = 450 steps",
    steps: [
      "1. Run 1 (unmasked full-seq loss, r=16, 114 steps, bs=16, LR 2e-4) scored 22.0% — worse than untuned Base 1.5B (43.0%).",
      "2. Prompt prose accounts for 77.7% of sequence tokens (274 / 352.5); masking prompt labels with -100 focuses supervision strictly on the 78.5-token JSON decision.",
      "3. Run 2 also scaled r=32/alpha=64 (36.9M params), 6 epochs (450 steps), bs=8, LR 3e-4 ($0.2062, 5.16 GB VRAM).",
      "4. Honest caveat: 6 variables changed together (confounded before/after); run-avg loss 0.0570, final step-450 loss 0.0063.",
    ],
    metrics: [
      { k: "ID Exact Jump", v: "22.0% → 88.0%" },
      { k: "Prompt Token Share", v: "77.7% masked" },
      { k: "Run-Avg / Step-450", v: "0.0570 / 0.0063" },
      { k: "A10G Train Cost", v: "$0.2062 (742.3s)" },
    ],
    ghostNote: "Isolating pure completion-only masking from the 3.9x step increase and rank bump requires one extra ~$0.21 control run.",
  },
  fault_guard: {
    title: "Guardrail Fault Recovery (Malformed JSON / PII Leak → 72B)",
    color: "#f85149",
    activePath: "path-fault-fallback",
    ticketBadge: "Fault Injection · 5 Modes × 10 ID Tickets",
    steps: [
      "1. Standard ticket enters QLoRA 1.5B fast path; controlled fault injected (malformed_json, markdown_fence, pii_leak, timeout, or invalid_enum).",
      "2. Stage 3 RoutingValidator catches 10/10 faults per mode (raw email/IP regex, Pydantic enums, strict JSON parser).",
      "3. Rejected output triggers Stage 4 automatic fallback to Qwen2.5-72B — recovering 10/10 valid JSON (8/10 exact match).",
      "4. Critical nuance: on real uncorrupted ID traces, routed_frontier_fallback = 0 because all 12 QLoRA misses were schema-valid semantic threshold errors.",
    ],
    metrics: [
      { k: "Faults Caught", v: "50 / 50 (5 modes)" },
      { k: "Valid-JSON Recov.", v: "100.0% (10/10)" },
      { k: "Exact Match Recov.", v: "80.0% (8/10)" },
      { k: "Clean-Run Fallbacks", v: "0 / 100 ID" },
    ],
    ghostNote: "Deterministic validators guarantee zero PII leaks and zero malformed JSON, but cannot catch schema-valid numeric threshold errors.",
  },
};

function buildFlowSvg() {
  return `
  <svg id="routing-flow-svg" viewBox="0 0 920 350" role="img" aria-label="Animated Hybrid Ticket Router flow diagram">
    <defs>
      <filter id="packet-glow" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="4" result="blur" />
        <feMerge>
          <feMergeNode in="blur" />
          <feMergeNode in="SourceGraphic" />
        </feMerge>
      </filter>
      <marker id="arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--border)" />
      </marker>
      <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#3fb950" />
      </marker>
      <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#e3b341" />
      </marker>
      <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#f85149" />
      </marker>
    </defs>

    <!-- Background subtle grid -->
    <rect x="0" y="0" width="920" height="350" rx="8" fill="var(--surface)" opacity="0.55" />

    <!-- Connector Paths (animated packets trace these exact paths) -->
    <!-- 1. In-Domain Fast Path: Ticket -> Gate -> QLoRA -> Validator -> Output -->
    <path id="path-id-fast" d="M 150 175 L 235 175 C 275 175, 290 92, 345 92 L 515 92 L 580 92 L 735 92 C 770 92, 775 175, 795 175"
          fill="none" stroke="#3fb950" stroke-width="2.5" stroke-opacity="0.4" marker-end="url(#arr-green)" />

    <!-- 2. OOD Escape Hatch: Ticket -> Gate -> Qwen-72B -> Output -->
    <path id="path-ood-escape" d="M 150 175 L 235 175 C 275 175, 290 262, 345 262 L 735 262 C 770 262, 775 175, 795 175"
          fill="none" stroke="#e3b341" stroke-width="2.5" stroke-opacity="0.4" marker-end="url(#arr-amber)" />

    <!-- 3. Fault Guardrail Fallback: Ticket -> Gate -> QLoRA -> Validator -> Fallback Arc -> Qwen-72B -> Output -->
    <path id="path-fault-fallback" d="M 150 175 L 235 175 C 275 175, 290 92, 345 92 L 650 92 C 660 155, 595 182, 535 205 C 495 220, 495 245, 520 262 L 735 262 C 770 262, 775 175, 795 175"
          fill="none" stroke="#f85149" stroke-width="2.2" stroke-dasharray="6,5" stroke-opacity="0.45" marker-end="url(#arr-red)" />

    <!-- Path Labels -->
    <text x="310" y="64" fill="#3fb950" font-size="11" font-family="var(--mono)" font-weight="600">Standard SLA (100/120) · 274 tok</text>
    <text x="305" y="294" fill="#e3b341" font-size="11" font-family="var(--mono)" font-weight="600">[RUNTIME POLICY ADDENDUM] (20/120) · 1,885 tok</text>
    <text x="582" y="182" fill="#f85149" font-size="10.5" font-family="var(--mono)" font-weight="600">Guard Reject → Fallback</text>

    <!-- Node 1: Incoming Ticket -->
    <g class="flow-node" id="node-ticket">
      <rect x="20" y="132" width="130" height="86" rx="9" fill="var(--surface-2)" stroke="var(--blue)" stroke-width="1.8" />
      <text x="85" y="156" text-anchor="middle" fill="var(--blue)" font-size="10.5" font-family="var(--mono)" font-weight="700">INCOMING TICKET</text>
      <text x="85" y="176" text-anchor="middle" fill="var(--text)" font-size="12" font-weight="600">Metadata + Prose</text>
      <text x="85" y="195" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">Raw PII inside</text>
    </g>

    <!-- Node 2: Stage 1 OOD Gate -->
    <g class="flow-node" id="node-gate">
      <rect x="195" y="136" width="110" height="78" rx="9" fill="var(--surface-2)" stroke="var(--violet)" stroke-width="1.8" />
      <text x="250" y="158" text-anchor="middle" fill="var(--violet)" font-size="10" font-family="var(--mono)" font-weight="700">STAGE 1 GATE</text>
      <text x="250" y="177" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="600">OOD Marker?</text>
      <text x="250" y="196" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">&lt;0.2 ms check</text>
    </g>

    <!-- Node 3: QLoRA 1.5B Fast Path -->
    <g class="flow-node" id="node-qlora">
      <rect x="345" y="44" width="195" height="96" rx="9" fill="var(--surface-2)" stroke="#3fb950" stroke-width="2" />
      <text x="442" y="66" text-anchor="middle" fill="#3fb950" font-size="10.5" font-family="var(--mono)" font-weight="700">STAGE 2 · QLORA 1.5B (bf16)</text>
      <text x="442" y="86" text-anchor="middle" fill="var(--text)" font-size="12.5" font-weight="700">r=32 · 36.9M LoRA</text>
      <text x="442" y="105" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">ID: 88% | Queue: 100%</text>
      <text x="442" y="123" text-anchor="middle" fill="#3fb950" font-size="10.5" font-family="var(--mono)">$0.562/10k (b=16) · OOD: 55%</text>
    </g>

    <!-- Node 4: RoutingValidator -->
    <g class="flow-node" id="node-validator">
      <rect x="578" y="48" width="155" height="88" rx="9" fill="var(--surface-2)" stroke="var(--blue)" stroke-width="1.8" />
      <text x="655" y="69" text-anchor="middle" fill="var(--blue)" font-size="10" font-family="var(--mono)" font-weight="700">STAGE 3 · GUARD</text>
      <text x="655" y="88" text-anchor="middle" fill="var(--text)" font-size="12" font-weight="600">RoutingValidator</text>
      <text x="655" y="106" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">Strict JSON + Enums</text>
      <text x="655" y="122" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">Zero Raw PII Regex</text>
    </g>

    <!-- Node 5: Frontier Qwen2.5-72B Escape Hatch -->
    <g class="flow-node" id="node-frontier">
      <rect x="375" y="216" width="290" height="90" rx="9" fill="var(--surface-2)" stroke="#e3b341" stroke-width="2" />
      <text x="520" y="238" text-anchor="middle" fill="#e3b341" font-size="10.5" font-family="var(--mono)" font-weight="700">STAGE 4 · ESCAPE HATCH / FALLBACK</text>
      <text x="520" y="258" text-anchor="middle" fill="var(--text)" font-size="12.5" font-weight="700">Prompted Qwen2.5-72B (3-Shot)</text>
      <text x="520" y="276" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">ID: 88% · OOD Override: 100%</text>
      <text x="520" y="293" text-anchor="middle" fill="#e3b341" font-size="10.5" font-family="var(--mono)">$6.854/10k (ID) · $7.135/10k (OOD)</text>
    </g>

    <!-- Node 6: Safe Output -->
    <g class="flow-node" id="node-output">
      <rect x="795" y="128" width="110" height="94" rx="9" fill="var(--surface-2)" stroke="var(--accent)" stroke-width="2" />
      <text x="850" y="150" text-anchor="middle" fill="var(--accent)" font-size="10" font-family="var(--mono)" font-weight="700">AUDIT OUTPUT</text>
      <text x="850" y="170" text-anchor="middle" fill="var(--text)" font-size="12" font-weight="700">Strict JSON</text>
      <text x="850" y="189" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">100% PII Clean</text>
      <text x="850" y="207" text-anchor="middle" fill="var(--accent)" font-size="10.5" font-family="var(--mono)">88% ID / 100% OOD</text>
    </g>

    <!-- Dynamic Scenario Pill Banner inside SVG -->
    <g id="svg-scenario-banner">
      <rect x="20" y="12" width="465" height="22" rx="5" fill="var(--surface-3)" stroke="var(--border)" />
      <text id="svg-ticket-label" x="30" y="27" fill="var(--text)" font-size="10.5" font-family="var(--mono)">TST-0031 · POL-VIP-10</text>
    </g>

    <!-- Animated Glowing Packet -->
    <g id="flow-packet" filter="url(#packet-glow)">
      <circle id="packet-halo" cx="150" cy="175" r="11" fill="#3fb950" opacity="0.32" />
      <circle id="packet-core" cx="150" cy="175" r="6" fill="#3fb950" stroke="#ffffff" stroke-width="1.8" />
    </g>
  </svg>`;
}

function renderFlowCaption(scenarioKey, activeStepIdx = 0) {
  const sc = FLOW_SCENARIOS[scenarioKey];
  const captionEl = document.getElementById("flow-caption");
  const stepsHtml = sc.steps
    .map(
      (st, i) => `<li class="${i === activeStepIdx ? "active-step" : ""}">${escapeHtml(st)}</li>`
    )
    .join("");
  const metricsHtml = sc.metrics
    .map(
      (m) => `
      <div class="flow-metric">
        <div class="k">${escapeHtml(m.k)}</div>
        <div class="v" style="color:${sc.color}">${escapeHtml(m.v)}</div>
      </div>`
    )
    .join("");

  captionEl.innerHTML = `
    <div>
      <h3 style="color:${sc.color}">${escapeHtml(sc.title)}</h3>
      <ul class="flow-step-list" style="margin-top:10px;">${stepsHtml}</ul>
    </div>
    <div>
      <div class="flow-metric-row">${metricsHtml}</div>
      <p class="muted" style="margin-top:10px;font-size:11.5px;line-height:1.45;">
        <strong>Real Benchmark Takeaway:</strong> ${escapeHtml(sc.ghostNote)}
      </p>
    </div>`;
}

function updateFlowHighlight(scenarioKey) {
  const sc = FLOW_SCENARIOS[scenarioKey];
  const paths = ["path-id-fast", "path-ood-escape", "path-fault-fallback"];
  paths.forEach((pid) => {
    const p = document.getElementById(pid);
    if (!p) return;
    const isActive = pid === sc.activePath;
    p.setAttribute("stroke-opacity", isActive ? "0.95" : "0.2");
    p.setAttribute("stroke-width", isActive ? "3.4" : "2");
  });

  const label = document.getElementById("svg-ticket-label");
  if (label) label.textContent = sc.ticketBadge;
  const halo = document.getElementById("packet-halo");
  const core = document.getElementById("packet-core");
  if (halo) halo.setAttribute("fill", sc.color);
  if (core) core.setAttribute("fill", sc.color);
}

function animateFlow(ts) {
  if (!FLOW_STATE.lastTs) FLOW_STATE.lastTs = ts;
  const dt = Math.min(80, ts - FLOW_STATE.lastTs);
  FLOW_STATE.lastTs = ts;

  if (FLOW_STATE.playing) {
    FLOW_STATE.progress = (FLOW_STATE.progress + dt / 4600) % 1;
  }

  const sc = FLOW_SCENARIOS[FLOW_STATE.scenario];
  const pathEl = document.getElementById(sc.activePath);
  const core = document.getElementById("packet-core");
  const halo = document.getElementById("packet-halo");

  if (pathEl && core && halo && typeof pathEl.getTotalLength === "function") {
    const len = pathEl.getTotalLength();
    const pt = pathEl.getPointAtLength(len * FLOW_STATE.progress);
    core.setAttribute("cx", pt.x.toFixed(1));
    core.setAttribute("cy", pt.y.toFixed(1));
    halo.setAttribute("cx", pt.x.toFixed(1));
    halo.setAttribute("cy", pt.y.toFixed(1));
    const pulse = 10 + 3.5 * Math.sin(ts / 180);
    halo.setAttribute("r", pulse.toFixed(1));

    const stepIdx = Math.min(3, Math.floor(FLOW_STATE.progress * 4));
    const listItems = document.querySelectorAll("#flow-caption .flow-step-list li");
    listItems.forEach((li, idx) => li.classList.toggle("active-step", idx === stepIdx));
  }

  FLOW_STATE.rafId = requestAnimationFrame(animateFlow);
}

function initFlowSection(data) {
  document.getElementById("flow-svg-host").innerHTML = buildFlowSvg();
  updateFlowHighlight(FLOW_STATE.scenario);
  renderFlowCaption(FLOW_STATE.scenario, 0);

  const playBtn = document.getElementById("flow-play-btn");
  const replayBtn = document.getElementById("flow-replay-btn");

  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reducedMotion) {
    FLOW_STATE.playing = false;
    FLOW_STATE.progress = 0.55;
    playBtn.textContent = "Play";
    playBtn.setAttribute("aria-pressed", "false");
  }

  playBtn.addEventListener("click", () => {
    FLOW_STATE.playing = !FLOW_STATE.playing;
    playBtn.textContent = FLOW_STATE.playing ? "Pause" : "Play";
    playBtn.setAttribute("aria-pressed", String(FLOW_STATE.playing));
  });

  replayBtn.addEventListener("click", () => {
    FLOW_STATE.progress = 0;
    FLOW_STATE.playing = true;
    playBtn.textContent = "Pause";
    playBtn.setAttribute("aria-pressed", "true");
  });

  document.querySelectorAll(".scenario-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".scenario-tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      FLOW_STATE.scenario = btn.dataset.scenario;
      FLOW_STATE.progress = 0;
      updateFlowHighlight(FLOW_STATE.scenario);
      renderFlowCaption(FLOW_STATE.scenario, 0);
    });
  });

  // OOD-share blended cost simulator
  const slider = document.getElementById("ood-share-slider");
  const updateMix = () => {
    const f = Number(slider.value) / 100;
    const qlCost16 = data.models["qlora_qwen25_1.5b"].in_domain.batched_cost_per_10k_tickets_usd;
    const qlCost1 = data.models["qlora_qwen25_1.5b"].in_domain.cost_per_10k_tickets_usd;
    const fOodCost = data.models["hybrid_qlora_plus_frontier"].ood.cost_per_10k_tickets_usd;
    const q72IdCost = data.models["frontier_qwen25_72b"].in_domain.cost_per_10k_tickets_usd;
    const blended16 = qlCost16 * (1 - f) + fOodCost * f;
    const blended1 = qlCost1 * (1 - f) + fOodCost * f;
    const blended72 = q72IdCost * (1 - f) + fOodCost * f;
    const savingsX = (blended72 / Math.max(blended16, 0.001)).toFixed(1);
    const qIdAcc = data.models["qlora_qwen25_1.5b"].in_domain.exact_match_rate;
    const qOodAcc = data.models["qlora_qwen25_1.5b"].ood.exact_match_rate;
    const hOodAcc = data.models["hybrid_qlora_plus_frontier"].ood.exact_match_rate;
    const hybAcc = (qIdAcc * (1 - f) + hOodAcc * f) * 100;
    const qlOnlyAcc = (qIdAcc * (1 - f) + qOodAcc * f) * 100;

    document.getElementById("ood-mix-readout").textContent =
      `${(f * 100).toFixed(1)}% OOD → ${usd(blended16, 3)} / 10k (b=16) · ${savingsX}x cheaper than 72B`;

    const rb = data.models["hybrid_qlora_plus_frontier"].routing_breakdown || {};
    document.getElementById("ood-mix-chips").innerHTML = `
      <span class="badge badge-ok">Hybrid Blended Acc: ${hybAcc.toFixed(1)}%</span>
      <span class="badge badge-err">QLoRA Alone Acc: ${qlOnlyAcc.toFixed(1)}%</span>
      <span class="badge badge-info">Blended b=1: ${usd(blended1, 3)}/10k</span>
      <span class="badge badge-violet">Measured Split: ${rb.routed_qlora ?? 100} QLoRA / ${rb.routed_frontier_ood ?? 20} OOD / ${rb.routed_frontier_fallback ?? 0} Fallback / ${rb.rejected ?? 0} Rej</span>`;
  };
  slider.addEventListener("input", updateMix);
  updateMix();

  FLOW_STATE.rafId = requestAnimationFrame(animateFlow);
}

/* ---------- Interactive Pareto Chart (CI Whiskers, Log-X, Zoom-Y, Tooltips, Frontier Line) ---------- */
function renderParetoChart(data) {
  const split = document.getElementById("pareto-split").value;
  const xMode = document.getElementById("pareto-x").value;
  const logX = document.getElementById("pareto-log-x").checked;
  const zoomY = document.getElementById("pareto-zoom-y").checked;
  const showCI = document.getElementById("pareto-show-ci").checked;

  const W = 560;
  const H = 290;
  const pad = { l: 54, r: 28, t: 22, b: 46 };
  const yMin = zoomY ? 30 : 0;
  const yMax = 104;

  const pts = MODEL_ORDER.filter((k) => data.models[k]).map((k) => {
    const m = data.models[k][split];
    const [ciLo, ciHi] = wilsonCI(m.exact_match_rate, m.count);
    let xVal = m.latency_p50_ms;
    if (xMode === "cost_b16") {
      xVal = m.batched_cost_per_10k_tickets_usd ?? m.cost_per_10k_tickets_usd;
    } else if (xMode === "cost_b1") {
      xVal = m.cost_per_10k_tickets_usd;
    }
    return {
      key: k,
      name: SHORT_NAMES[k],
      x: Math.max(xVal, 0.05),
      y: m.exact_match_rate * 100,
      ciLo: ciLo * 100,
      ciHi: ciHi * 100,
      color: MODEL_COLORS[k],
      promptTok: m.avg_prompt_tokens,
      p50: m.latency_p50_ms,
      p95: m.latency_p95_ms,
      cost16: m.batched_cost_per_10k_tickets_usd,
      cost1: m.cost_per_10k_tickets_usd,
      n: m.count,
    };
  });

  const minRawX = Math.min(...pts.map((p) => p.x));
  const maxRawX = Math.max(...pts.map((p) => p.x));
  const xDomainMin = logX ? minRawX * 0.72 : 0;
  const xDomainMax = logX ? maxRawX * 1.35 : maxRawX * 1.15;

  const sx = (v) => {
    if (logX) {
      const a = Math.log10(xDomainMin);
      const b = Math.log10(xDomainMax);
      return pad.l + ((Math.log10(Math.max(v, xDomainMin)) - a) / (b - a)) * (W - pad.l - pad.r);
    }
    return pad.l + ((v - xDomainMin) / (xDomainMax - xDomainMin)) * (W - pad.l - pad.r);
  };
  const sy = (v) => {
    const clamped = Math.max(yMin, Math.min(yMax, v));
    return H - pad.b - ((clamped - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
  };

  // Non-dominated Pareto frontier (minimize x, maximize y)
  const sortedByX = [...pts].sort((a, b) => a.x - b.x || b.y - a.y);
  const frontier = [];
  let bestY = -1;
  for (const p of sortedByX) {
    if (p.y > bestY + 0.05) {
      frontier.push(p);
      bestY = p.y;
    }
  }

  // Y gridlines
  const yTicks = zoomY ? [40, 55, 70, 85, 100] : [0, 25, 50, 75, 100];
  const gridY = yTicks
    .map(
      (g) => `
      <line x1="${pad.l}" y1="${sy(g).toFixed(1)}" x2="${W - pad.r}" y2="${sy(g).toFixed(1)}" stroke="var(--border)" stroke-dasharray="3,3" />
      <text x="${pad.l - 8}" y="${(sy(g) + 4).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">${g}%</text>`
    )
    .join("");

  // X ticks
  const xTicks = logX
    ? (xMode === "latency" ? [1000, 1500, 2000, 3000, 4500] : [0.5, 1, 2, 5, 10])
        .filter((t) => t >= xDomainMin * 0.95 && t <= xDomainMax * 1.05)
    : [0, 0.25, 0.5, 0.75, 1].map((f) => xDomainMin + f * (xDomainMax - xDomainMin));

  const gridX = xTicks
    .map((t) => {
      const px = sx(t);
      const lbl = xMode === "latency" ? `${Math.round(t)}` : `$${t < 2 ? t.toFixed(2) : t.toFixed(1)}`;
      return `
        <line x1="${px.toFixed(1)}" y1="${pad.t}" x2="${px.toFixed(1)}" y2="${H - pad.b}" stroke="var(--border)" stroke-opacity="0.45" />
        <text x="${px.toFixed(1)}" y="${H - pad.b + 15}" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">${lbl}</text>`;
    })
    .join("");

  const frontierSvg =
    frontier.length > 1
      ? `<polyline fill="none" stroke="var(--accent)" stroke-width="1.8" stroke-dasharray="5,4" stroke-opacity="0.7" points="${frontier
          .map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
          .join(" ")}" />`
      : frontier.length === 1
      ? `<circle cx="${sx(frontier[0].x).toFixed(1)}" cy="${sy(frontier[0].y).toFixed(1)}" r="13" fill="none" stroke="var(--accent)" stroke-width="1.6" stroke-dasharray="3,3" stroke-opacity="0.85" />`
      : "";

  // Manual smart offsets to guarantee zero label collisions for overlapping points
  const labelOffsets = {
    in_domain: {
      "qlora_qwen25_1.5b": { dx: 11, dy: -11, anchor: "start", jx: -3 },
      "hybrid_qlora_plus_frontier": { dx: 11, dy: 16, anchor: "start", jx: 4 },
      "base_qwen25_1.5b": { dx: 11, dy: 4, anchor: "start", jx: 0 },
      "frontier_qwen25_72b": { dx: -11, dy: -11, anchor: "end", jx: 0 },
      "frontier_llama33_70b": { dx: -11, dy: 16, anchor: "end", jx: 0 },
    },
    ood: {
      "base_qwen25_1.5b": { dx: 10, dy: -9, anchor: "start", jx: 0 },
      "qlora_qwen25_1.5b": { dx: 11, dy: 5, anchor: "start", jx: 0 },
      "frontier_qwen25_72b": { dx: -10, dy: -9, anchor: "end", jx: -4 },
      "hybrid_qlora_plus_frontier": { dx: -10, dy: 18, anchor: "end", jx: 4 },
      "frontier_llama33_70b": { dx: -10, dy: 5, anchor: "end", jx: 0 },
    },
  };

  const dotsSvg = pts
    .map((p) => {
      const off = (labelOffsets[split] && labelOffsets[split][p.key]) || { dx: 10, dy: -8, anchor: "start", jx: 0 };
      const cx = sx(p.x) + off.jx;
      const cy = sy(p.y);
      const ciSvg = showCI
        ? `<line x1="${cx.toFixed(1)}" y1="${sy(p.ciHi).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${sy(p.ciLo).toFixed(1)}" stroke="${p.color}" stroke-width="1.8" stroke-opacity="0.55" />
           <line x1="${(cx - 4).toFixed(1)}" y1="${sy(p.ciHi).toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${sy(p.ciHi).toFixed(1)}" stroke="${p.color}" stroke-width="1.5" stroke-opacity="0.65" />
           <line x1="${(cx - 4).toFixed(1)}" y1="${sy(p.ciLo).toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${sy(p.ciLo).toFixed(1)}" stroke="${p.color}" stroke-width="1.5" stroke-opacity="0.65" />`
        : "";
      const isHybrid = p.key === "hybrid_qlora_plus_frontier";
      const marker = isHybrid
        ? `<rect x="${(cx - 6.5).toFixed(1)}" y="${(cy - 6.5).toFixed(1)}" width="13" height="13" rx="3" transform="rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})" fill="${p.color}" stroke="var(--surface)" stroke-width="2" class="pareto-pt" data-key="${p.key}" />`
        : `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="${p.color}" stroke="var(--surface)" stroke-width="2" class="pareto-pt" data-key="${p.key}" />`;
      return `
        <g class="pareto-group" data-key="${p.key}" tabindex="0" role="button" aria-label="${escapeHtml(p.name)} ${p.y.toFixed(1)} percent" style="cursor:pointer;">
          ${ciSvg}
          ${marker}
          <text x="${(cx + off.dx).toFixed(1)}" y="${(cy + off.dy).toFixed(1)}" text-anchor="${off.anchor}" fill="var(--text)" font-size="11" font-family="var(--mono)" font-weight="600">${escapeHtml(p.name)} (${p.y.toFixed(0)}%)</text>
        </g>`;
    })
    .join("");

  const xLabel =
    xMode === "cost_b16"
      ? "Cost per 10k Tickets — USD (GPU b=16 saturated vs API; left is cheaper)"
      : xMode === "cost_b1"
      ? "Cost per 10k Tickets — USD (GPU b=1 unbatched vs API; left is cheaper)"
      : "Latency p50 — ms (batch=1 measured; left is faster)";

  document.getElementById("pareto-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="280">
      ${gridY}
      ${gridX}
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="var(--muted)" />
      <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--muted)" />
      ${frontierSvg}
      ${dotsSvg}
      <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">${escapeHtml(xLabel)}</text>
    </svg>`;

  document.getElementById("pareto-footnote").textContent =
    split === "in_domain"
      ? "Note: QLoRA 1.5B and Hybrid Router share identical in-domain coordinates (diamond offset slightly for visibility) because 100% of ID tickets route through QLoRA with 0 guard fallbacks."
      : "Note: On OOD explicit addenda (n=20), Hybrid Router forwards to Qwen2.5-72B by construction (100% exact, diamond offset slightly). QLoRA alone drops to 55% (95% CI [34.2%, 74.2%]).";

  // Wire hover tooltips
  const tooltip = document.getElementById("pareto-tooltip");
  const ptMap = Object.fromEntries(pts.map((p) => [p.key, p]));
  const chartBox = document.getElementById("pareto-chart").parentElement;

  document.querySelectorAll("#pareto-chart .pareto-group").forEach((g) => {
    const showTip = (clientX, clientY) => {
      const p = ptMap[g.dataset.key];
      if (!p) return;
      tooltip.innerHTML = `
        <strong style="color:${p.color}">${escapeHtml(p.name)}</strong>
        <div class="mono-sm" style="margin-top:4px;color:var(--text);">Exact: ${p.y.toFixed(1)}% (n=${p.n})</div>
        <div class="mono-sm">95% Wilson CI: [${p.ciLo.toFixed(1)}%, ${p.ciHi.toFixed(1)}%]</div>
        <div class="mono-sm">Prompt: ${p.promptTok.toFixed(1)} tok</div>
        <div class="mono-sm">Latency (b=1): ${p.p50.toFixed(0)} / ${p.p95.toFixed(0)} ms</div>
        <div class="mono-sm">$/10k: ${p.cost16 != null ? `${usd(p.cost16, 3)} (b16) / ` : ""}${usd(p.cost1, 3)} (b1/API)</div>`;
      tooltip.classList.remove("hidden");
      const rect = chartBox.getBoundingClientRect();
      const left = Math.min(rect.width - 235, Math.max(8, clientX - rect.left + 12));
      const top = Math.max(8, clientY - rect.top - 24);
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    };
    g.addEventListener("mouseenter", (ev) => showTip(ev.clientX, ev.clientY));
    g.addEventListener("focus", () => {
      const r = g.getBoundingClientRect();
      showTip(r.left + r.width / 2, r.top);
    });
    g.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
    g.addEventListener("blur", () => tooltip.classList.add("hidden"));
  });
}

/* ---------- Interactive Payback & GPU Utilization Simulator ---------- */
function renderPaybackSimulator(data) {
  const mode = document.getElementById("payback-mode").value;
  const batch = document.getElementById("payback-batch").value;
  const incRun1 = document.getElementById("payback-inc-run1").checked;
  const sliderVal = Number(document.getElementById("payback-slider").value); // 0..1000

  const trCost = Number(data.training.training_cost_usd) + (incRun1 ? 0.1301 : 0);
  const ql = data.models["qlora_qwen25_1.5b"].in_domain;
  const q72 = data.models["frontier_qwen25_72b"].in_domain;
  const l70 = data.models["frontier_llama33_70b"].in_domain;
  const gpuRateHr = Number(data.hardware.gpu_hourly_rate_usd || 1.0);

  const qlPerTicket =
    (batch === "b16" ? ql.batched_cost_per_10k_tickets_usd : ql.cost_per_10k_tickets_usd) / 10000;
  const q72PerTicket = q72.cost_per_10k_tickets_usd / 10000;
  const l70PerTicket = l70.cost_per_10k_tickets_usd / 10000;

  const W = 540;
  const H = 205;
  const pad = { l: 56, r: 20, t: 18, b: 36 };

  if (mode === "volume") {
    // Log scale 100 -> 1,000,000
    const logMin = 2; // 10^2 = 100
    const logMax = 6; // 10^6 = 1,000,000
    const tickets = Math.round(Math.pow(10, logMin + (sliderVal / 1000) * (logMax - logMin)));

    document.getElementById("payback-slider-label").textContent = "Cumulative Ticket Volume (log scale)";
    document.getElementById("payback-slider-readout").textContent = `${fmtInt(tickets)} tickets`;
    document.getElementById("payback-ticks").innerHTML =
      "<span>100</span><span>1,000</span><span>10,000</span><span>100,000</span><span>1,000,000</span>";

    const qlTotal = trCost + tickets * qlPerTicket;
    const q72Total = tickets * q72PerTicket;
    const l70Total = tickets * l70PerTicket;
    const save72 = q72Total - qlTotal;
    const save70 = l70Total - qlTotal;
    const be72 = Math.ceil(trCost / Math.max(q72PerTicket - qlPerTicket, 1e-9));
    const be70 = Math.ceil(trCost / Math.max(l70PerTicket - qlPerTicket, 1e-9));

    // Plot cumulative cost across 100..max(tickets*1.2, 5000) on log-X
    const chartLogMax = Math.max(3.6, Math.log10(tickets) + 0.35);
    const sampleN = 40;
    const xs = Array.from({ length: sampleN }, (_, i) =>
      Math.pow(10, logMin + (i / (sampleN - 1)) * (chartLogMax - logMin))
    );
    const maxY = Math.max(xs[xs.length - 1] * l70PerTicket, trCost * 2.2);
    const sx = (v) => pad.l + ((Math.log10(v) - logMin) / (chartLogMax - logMin)) * (W - pad.l - pad.r);
    const sy = (v) => H - pad.b - (v / maxY) * (H - pad.t - pad.b);

    const line = (fn) => xs.map((x) => `${sx(x).toFixed(1)},${sy(fn(x)).toFixed(1)}`).join(" ");
    const beX = sx(Math.min(Math.pow(10, chartLogMax), Math.max(100, be72)));
    const curX = sx(tickets);

    document.getElementById("payback-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="205">
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="var(--muted)" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--muted)" />
        <polyline fill="none" stroke="#e3b341" stroke-width="2" points="${line((x) => x * l70PerTicket)}" />
        <polyline fill="none" stroke="#58a6ff" stroke-width="2.2" points="${line((x) => x * q72PerTicket)}" />
        <polyline fill="none" stroke="#3fb950" stroke-width="2.6" points="${line((x) => trCost + x * qlPerTicket)}" />
        <line x1="${beX.toFixed(1)}" y1="${pad.t}" x2="${beX.toFixed(1)}" y2="${H - pad.b}" stroke="var(--accent)" stroke-dasharray="4,3" />
        <text x="${Math.min(W - 95, beX + 5).toFixed(1)}" y="${pad.t + 12}" fill="var(--accent)" font-size="10" font-family="var(--mono)">Payback: ${fmtInt(be72)} tix</text>
        <line x1="${curX.toFixed(1)}" y1="${pad.t}" x2="${curX.toFixed(1)}" y2="${H - pad.b}" stroke="var(--text)" stroke-opacity="0.55" stroke-dasharray="2,2" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(qlTotal).toFixed(1)}" r="4.5" fill="#3fb950" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(q72Total).toFixed(1)}" r="4.5" fill="#58a6ff" />
        <text x="${pad.l - 6}" y="${pad.t + 6}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">$${maxY < 10 ? maxY.toFixed(2) : maxY.toFixed(0)}</text>
        <text x="${pad.l - 6}" y="${H - pad.b}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">$0</text>
        <text x="${W - pad.r}" y="${pad.t + 12}" text-anchor="end" fill="#e3b341" font-size="10" font-family="var(--mono)">Llama-70B</text>
        <text x="${W - pad.r}" y="${pad.t + 25}" text-anchor="end" fill="#58a6ff" font-size="10" font-family="var(--mono)">Qwen-72B</text>
        <text x="${W - pad.r}" y="${pad.t + 38}" text-anchor="end" fill="#3fb950" font-size="10" font-family="var(--mono)">QLoRA (train+serve)</text>
        <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10" font-family="var(--mono)">Cumulative Tickets (log scale) · Marker at ${fmtInt(tickets)}</text>
      </svg>`;

    document.getElementById("payback-cards").innerHTML = `
      <div class="mini-stat"><div class="k">QLoRA Total (Train+Serve)</div><div class="v" style="color:var(--accent)">${usd(qlTotal, 2)}</div><div class="s">Train: ${usd(trCost, 4)}</div></div>
      <div class="mini-stat"><div class="k">Qwen2.5-72B API</div><div class="v" style="color:var(--blue)">${usd(q72Total, 2)}</div><div class="s">Payback: ${fmtInt(be72)} tix</div></div>
      <div class="mini-stat"><div class="k">Net Savings vs 72B</div><div class="v" style="color:${save72 >= 0 ? "var(--accent)" : "var(--red)"}">${save72 >= 0 ? "+" : "-"}${usd(Math.abs(save72), 2)}</div><div class="s">${q72Total > 0 ? `${((save72 / q72Total) * 100).toFixed(1)}% delta` : "—"}</div></div>
      <div class="mini-stat"><div class="k">Net Savings vs Llama-70B</div><div class="v" style="color:${save70 >= 0 ? "var(--accent)" : "var(--red)"}">${save70 >= 0 ? "+" : "-"}${usd(Math.abs(save70), 2)}</div><div class="s">Payback: ${fmtInt(be70)} tix</div></div>`;
  } else {
    // Dedicated $1.00/hr GPU utilization crossover (50 -> 18,000 tickets/hr)
    const logMin = Math.log10(50);
    const logMax = Math.log10(18000);
    const tph = Math.round(Math.pow(10, logMin + (sliderVal / 1000) * (logMax - logMin)));
    const b16Cap = (ql.batch16_completion_tok_per_sec / ql.avg_completion_tokens) * 3600;
    const b1Cap = 3600 / (ql.latency_mean_ms / 1000);
    const cap = batch === "b16" ? b16Cap : b1Cap;
    const gpusNeeded = Math.max(1, Math.ceil(tph / cap));
    const utilPct = Math.min(100, (tph / (gpusNeeded * cap)) * 100);

    const gpuHrCost = gpusNeeded * gpuRateHr;
    const q72HrCost = tph * q72PerTicket;
    const l70HrCost = tph * l70PerTicket;
    const xover72 = Math.round(gpuRateHr / q72PerTicket); // 1,459 tickets/hr
    const xover70 = Math.round(gpuRateHr / l70PerTicket); // 889 tickets/hr

    document.getElementById("payback-slider-label").textContent = "Sustained Throughput (Dedicated $1/hr A10G)";
    document.getElementById("payback-slider-readout").textContent = `${fmtInt(tph)} tickets/hr (${utilPct.toFixed(1)}% of ${gpusNeeded} GPU${gpusNeeded > 1 ? "s" : ""})`;
    document.getElementById("payback-ticks").innerHTML =
      "<span>50/hr</span><span>250/hr</span><span>1,459/hr (72B)</span><span>5,000/hr</span><span>18,000/hr</span>";

    const sampleN = 45;
    const xs = Array.from({ length: sampleN }, (_, i) =>
      Math.pow(10, logMin + (i / (sampleN - 1)) * (logMax - logMin))
    );
    const maxY = Math.max(18000 * q72PerTicket, 4.0);
    const sx = (v) => pad.l + ((Math.log10(v) - logMin) / (logMax - logMin)) * (W - pad.l - pad.r);
    const sy = (v) => H - pad.b - (Math.min(v, maxY) / maxY) * (H - pad.t - pad.b);

    const line = (fn) => xs.map((x) => `${sx(x).toFixed(1)},${sy(fn(x)).toFixed(1)}`).join(" ");
    const xoX = sx(xover72);
    const curX = sx(tph);

    document.getElementById("payback-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="205">
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="var(--muted)" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--muted)" />
        <polyline fill="none" stroke="#e3b341" stroke-width="2" points="${line((x) => x * l70PerTicket)}" />
        <polyline fill="none" stroke="#58a6ff" stroke-width="2.2" points="${line((x) => x * q72PerTicket)}" />
        <polyline fill="none" stroke="#3fb950" stroke-width="2.6" points="${line((x) => Math.max(1, Math.ceil(x / cap)) * gpuRateHr)}" />
        <line x1="${xoX.toFixed(1)}" y1="${pad.t}" x2="${xoX.toFixed(1)}" y2="${H - pad.b}" stroke="var(--amber)" stroke-dasharray="4,3" />
        <text x="${(xoX + 5).toFixed(1)}" y="${pad.t + 12}" fill="var(--amber)" font-size="10" font-family="var(--mono)">72B crossover: ${fmtInt(xover72)}/hr</text>
        <line x1="${curX.toFixed(1)}" y1="${pad.t}" x2="${curX.toFixed(1)}" y2="${H - pad.b}" stroke="var(--text)" stroke-opacity="0.55" stroke-dasharray="2,2" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(gpuHrCost).toFixed(1)}" r="4.5" fill="#3fb950" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(q72HrCost).toFixed(1)}" r="4.5" fill="#58a6ff" />
        <text x="${pad.l - 6}" y="${pad.t + 6}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">$${maxY.toFixed(0)}/hr</text>
        <text x="${pad.l - 6}" y="${H - pad.b}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">$0/hr</text>
        <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10" font-family="var(--mono)">Sustained Throughput (tickets/hr, log scale) · 1 A10G = $1.00/hr ($720/mo)</text>
      </svg>`;

    const verdict =
      gpuHrCost <= q72HrCost
        ? `Dedicated A10G WINS (-${usd(q72HrCost - gpuHrCost, 2)}/hr)`
        : `72B API WINS (-${usd(gpuHrCost - q72HrCost, 2)}/hr)`;

    document.getElementById("payback-cards").innerHTML = `
      <div class="mini-stat"><div class="k">Dedicated A10G Cost</div><div class="v" style="color:var(--accent)">${usd(gpuHrCost, 2)}/hr</div><div class="s">${usd(gpuHrCost * 720, 0)}/mo · ${gpusNeeded} GPU(s)</div></div>
      <div class="mini-stat"><div class="k">Qwen-72B Pay-Per-Tok</div><div class="v" style="color:var(--blue)">${usd(q72HrCost, 2)}/hr</div><div class="s">Crossover: ${fmtInt(xover72)}/hr</div></div>
      <div class="mini-stat"><div class="k">Llama-70B Pay-Per-Tok</div><div class="v" style="color:var(--amber)">${usd(l70HrCost, 2)}/hr</div><div class="s">Crossover: ${fmtInt(xover70)}/hr</div></div>
      <div class="mini-stat"><div class="k">Winner at ${fmtInt(tph)}/hr</div><div class="v" style="font-size:12.5px;color:${gpuHrCost <= q72HrCost ? "var(--accent)" : "var(--amber)"}">${escapeHtml(verdict)}</div><div class="s">Cap: ${fmtInt(cap)}/hr (${batch})</div></div>`;
  }
}

/* ---------- Comparison Table (Separated Operating Points) ---------- */
function renderComparisonTable(data) {
  const hw = data.hardware || {};
  document.getElementById("provenance-note").textContent =
    `Measured on ${hw.gpu_name || "NVIDIA A10G"} (${hw.hf_flavor || "a10g-small"}, ${hw.gpu_vram_total_gb} GB VRAM, $${hw.gpu_hourly_rate_usd}/hr) + HF Inference Router | Seed ${data.dataset?.seed ?? 20260401} | 100 In-Domain + 20 OOD tickets`;

  const rows = MODEL_ORDER.filter((k) => data.models[k]).map((k) => {
    const m = data.models[k];
    const id = m.in_domain;
    const ood = m.ood;
    const idCI = wilsonCI(id.exact_match_rate, id.count);
    const oodCI = wilsonCI(ood.exact_match_rate, ood.count);
    const b16Cell =
      id.batched_cost_per_10k_tickets_usd != null
        ? `${usd(id.batched_cost_per_10k_tickets_usd, 3)}<span class="ci-sub">${id.batch16_completion_tok_per_sec || 388.1} tok/s</span>`
        : `<span class="muted">API (pay-per-tok)</span>`;
    const oodNote = k === "hybrid_qlora_plus_frontier" ? " (by marker)" : "";
    return `
      <tr>
        <td>
          <strong style="color:${MODEL_COLORS[k]}">${escapeHtml(m.display_name)}</strong>
          <div class="muted">${escapeHtml(m.prompt_mode)}</div>
        </td>
        <td class="num">${id.avg_prompt_tokens.toFixed(1)}</td>
        <td class="num">
          <span class="badge ${badgeClass(id.exact_match_rate)}">${pct(id.exact_match_rate)}</span>
          <span class="ci-sub">[${(idCI[0] * 100).toFixed(1)}%, ${(idCI[1] * 100).toFixed(1)}%]</span>
        </td>
        <td class="num">${pct(id.json_valid_rate, 0)} / ${pct(id.pii_redaction_pass_rate, 0)}</td>
        <td class="num">
          <span class="badge ${badgeClass(ood.exact_match_rate)}">${pct(ood.exact_match_rate)}${oodNote}</span>
          <span class="ci-sub">[${(oodCI[0] * 100).toFixed(1)}%, ${(oodCI[1] * 100).toFixed(1)}%]</span>
        </td>
        <td class="num">${id.latency_p50_ms.toFixed(1)} / ${id.latency_p95_ms.toFixed(1)} ms</td>
        <td class="num">${usd(id.cost_per_10k_tickets_usd, 3)}</td>
        <td class="num">${b16Cell}</td>
      </tr>`;
  });
  document.getElementById("comparison-tbody").innerHTML = rows.join("");
}

/* ---------- Per-Field Accuracy Bars & Real Error Summary ---------- */
function renderFieldAccuracy(data) {
  const models = [
    { key: "qlora_qwen25_1.5b", label: "QLoRA 1.5B" },
    { key: "frontier_qwen25_72b", label: "Qwen-72B" },
    { key: "frontier_llama33_70b", label: "Llama-70B" },
    { key: "base_qwen25_1.5b", label: "Base 1.5B" },
  ];

  const html = STRUCTURED_FIELDS.map((field) => {
    const qVal = data.models["qlora_qwen25_1.5b"].in_domain.field_accuracy[field];
    const bars = models
      .map((m) => {
        const val = data.models[m.key].in_domain.field_accuracy[field];
        return `
          <span style="color:${MODEL_COLORS[m.key]}">${escapeHtml(m.label)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${(val * 100).toFixed(1)}%;background:${MODEL_COLORS[m.key]}"></div></div>
          <span style="text-align:right">${(val * 100).toFixed(0)}%</span>`;
      })
      .join("");
    return `
      <div class="field-row">
        <div class="field-row-head">
          <strong>${escapeHtml(field)}</strong>
          <span class="badge ${badgeClass(qVal)}">QLoRA ${(qVal * 100).toFixed(0)}%</span>
        </div>
        <div class="field-bar-grid">${bars}</div>
      </div>`;
  }).join("");

  document.getElementById("field-accuracy-chart").innerHTML = html;

  // Dynamic error overlap summary from diffs.json
  const idItems = DIFFS.filter((d) => d.split === "test");
  const oodItems = DIFFS.filter((d) => d.split === "ood");
  const qOnly = idItems.filter(
    (d) => d.models["qlora_qwen25_1.5b"]?.exact_match && !d.models["frontier_qwen25_72b"]?.exact_match
  ).length;
  const fOnly = idItems.filter(
    (d) => !d.models["qlora_qwen25_1.5b"]?.exact_match && d.models["frontier_qwen25_72b"]?.exact_match
  ).length;
  const bothMiss = idItems.filter(
    (d) => !d.models["qlora_qwen25_1.5b"]?.exact_match && !d.models["frontier_qwen25_72b"]?.exact_match
  ).length;
  const oodSlaOnly = oodItems.filter((d) => {
    const m = d.models["qlora_qwen25_1.5b"];
    if (!m || m.exact_match || !m.field_matches) return false;
    return m.field_matches.queue && m.field_matches.policy_code && !m.field_matches.sla_hours;
  }).length;
  const oodFullOverride = oodItems.filter((d) => {
    const m = d.models["qlora_qwen25_1.5b"];
    return m && !m.exact_match && m.field_matches && !m.field_matches.policy_code;
  }).length;

  document.getElementById("error-summary-box").innerHTML = `
    <strong>Disaggregated Error Overlap (from <code>diffs.json</code>):</strong>
    In-domain QLoRA vs Qwen-72B: <strong>${qOnly} QLoRA-only wins</strong> (incl. 3 <code>POL-VIP-10</code> overrides 72B missed), <strong>${fOnly} 72B-only wins</strong> (numeric thresholds on <code>POL-BILLING-07</code> &amp; <code>POL-IAM-05</code>), and only <strong>${bothMiss} shared misses</strong> (<code>POL-OUTAGE-04</code>).
    On OOD (9 QLoRA misses): <strong>${oodSlaOnly} SLA-value snaps</strong> (copied novel queue/policy but snapped 8h/6h &rarr; 4h) + <strong>${oodFullOverride} full policy-prior overrides</strong>.`;
}

/* ---------- Log-Scale Training Loss Curve & Economics ---------- */
function renderLossAndEconomics(data) {
  const tr = data.training || {};
  const hist = tr.loss_history || [];
  const logY = document.getElementById("loss-log-y").checked;
  const W = 540;
  const H = 215;
  const pad = { l: 54, r: 22, t: 18, b: 36 };

  const lastStep = hist.length ? hist[hist.length - 1] : null;
  document.getElementById("training-meta").textContent =
    `${tr.quantization} | LoRA r=${tr.lora_r}, alpha=${tr.lora_alpha} (${(tr.trainable_params / 1e6).toFixed(1)}M params) | ${tr.train_examples} ex × ${tr.epochs} ep (450 steps) | mean=${tr.final_train_loss}, step-450=${lastStep ? lastStep.loss : "—"}`;

  if (hist.length > 1) {
    const maxStep = Math.max(...hist.map((h) => h.step));
    const minLoss = 0.005;
    const maxLoss = 1.0;
    const sx = (s) => pad.l + (s / maxStep) * (W - pad.l - pad.r);
    const sy = (l) => {
      if (logY) {
        const a = Math.log10(minLoss);
        const b = Math.log10(maxLoss);
        return H - pad.b - ((Math.log10(Math.max(minLoss, l)) - a) / (b - a)) * (H - pad.t - pad.b);
      }
      return H - pad.b - (l / maxLoss) * (H - pad.t - pad.b);
    };

    const yTicks = logY ? [1.0, 0.3, 0.1, 0.03, 0.01, 0.005] : [1.0, 0.75, 0.5, 0.25, 0.0];
    const gridY = yTicks
      .map(
        (t) => `
        <line x1="${pad.l}" y1="${sy(t).toFixed(1)}" x2="${W - pad.r}" y2="${sy(t).toFixed(1)}" stroke="var(--border)" stroke-dasharray="3,3" />
        <text x="${pad.l - 7}" y="${(sy(t) + 3.5).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">${t}</text>`
      )
      .join("");

    const xTicks = [0, 90, 180, 270, 360, 450];
    const gridX = xTicks
      .map(
        (s) =>
          `<text x="${sx(s).toFixed(1)}" y="${H - pad.b + 14}" text-anchor="middle" fill="var(--muted)" font-size="10" font-family="var(--mono)">${s}</text>`
      )
      .join("");

    const poly = hist.map((h) => `${sx(h.step).toFixed(1)},${sy(h.loss).toFixed(1)}`).join(" ");
    const pts = hist
      .map(
        (h) =>
          `<circle cx="${sx(h.step).toFixed(1)}" cy="${sy(h.loss).toFixed(1)}" r="3" fill="var(--accent)"><title>Step ${h.step} (epoch ${h.epoch}): loss=${h.loss}</title></circle>`
      )
      .join("");

    const meanY = sy(tr.final_train_loss);
    const lastX = sx(lastStep.step);
    const lastY = sy(lastStep.loss);

    document.getElementById("loss-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="215">
        ${gridY}
        ${gridX}
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="var(--muted)" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--muted)" />
        <line x1="${pad.l}" y1="${meanY.toFixed(1)}" x2="${W - pad.r}" y2="${meanY.toFixed(1)}" stroke="var(--amber)" stroke-dasharray="4,3" />
        <text x="${W - pad.r - 4}" y="${(meanY - 5).toFixed(1)}" text-anchor="end" fill="var(--amber)" font-size="10" font-family="var(--mono)">Run-avg loss: ${tr.final_train_loss}</text>
        <polyline fill="none" stroke="var(--accent)" stroke-width="2.4" points="${poly}" />
        ${pts}
        <text x="${(lastX - 8).toFixed(1)}" y="${(lastY - 8).toFixed(1)}" text-anchor="end" fill="var(--accent)" font-size="10" font-family="var(--mono)" font-weight="600">Step 450: ${lastStep.loss}</text>
        <text x="${(W + pad.l) / 2}" y="${H - 5}" text-anchor="middle" fill="var(--muted)" font-size="10" font-family="var(--mono)">Optimizer Step (Completion-Only Loss${logY ? ", Log Scale" : ""})</text>
      </svg>`;
  }

  const econ = data.economics || {};
  const hw = data.hardware || {};
  const q72PerTicket = data.models["frontier_qwen25_72b"].in_domain.cost_per_10k_tickets_usd / 10000;
  const xover72 = Math.round(Number(hw.gpu_hourly_rate_usd || 1.0) / Math.max(q72PerTicket, 1e-9));
  const b16Cap =
    (data.models["qlora_qwen25_1.5b"].in_domain.batch16_completion_tok_per_sec /
      data.models["qlora_qwen25_1.5b"].in_domain.avg_completion_tokens) *
    3600;
  const stats = [
    { k: "Train Wall Time", v: `${tr.wall_clock_seconds} s`, s: `$${tr.training_cost_usd} A10G` },
    { k: "Peak Train / Infer VRAM", v: `${hw.qlora_train_peak_vram_gb} / ${hw.qlora_infer_peak_vram_gb} GB`, s: `of ${hw.gpu_vram_total_gb} GB` },
    { k: "Prompt Token Cut", v: `${econ.prompt_token_reduction_factor}x fewer`, s: `${data.models["qlora_qwen25_1.5b"].in_domain.avg_prompt_tokens.toFixed(0)} vs ${data.models["frontier_qwen25_72b"].in_domain.avg_prompt_tokens.toFixed(0)} tok` },
    { k: "Fixed GPU Crossover", v: `${fmtInt(xover72)} tix/hr`, s: `${((xover72 / b16Cap) * 100).toFixed(1)}% of b=16 cap` },
  ];
  document.getElementById("economics-grid").innerHTML = stats
    .map(
      (s) =>
        `<div class="mini-stat"><div class="k">${escapeHtml(s.k)}</div><div class="v">${escapeHtml(s.v)}</div><div class="s">${escapeHtml(s.s)}</div></div>`
    )
    .join("");
}

/* ---------- Fault Table ---------- */
function renderFaultTable(data) {
  const fi = data.fault_injection || {};
  const rows = Object.entries(fi).map(
    ([mode, v]) => `
    <tr>
      <td><code>${escapeHtml(mode)}</code></td>
      <td class="num">${v.injected_tickets}</td>
      <td class="num">${v.faults_caught_by_guard} / ${v.injected_tickets}</td>
      <td class="num">${v.recovered_valid_json} / ${v.injected_tickets}</td>
      <td class="num">${v.recovered_exact_match} / ${v.injected_tickets}</td>
      <td class="num"><span class="badge ${badgeClass(v.recovery_rate)}">${pct(v.recovery_rate)}</span></td>
    </tr>`
  );
  document.getElementById("fault-tbody").innerHTML = rows.join("");
}

/* ---------- Side-by-Side Field-Level Prediction Error Inspector ---------- */
function filteredDiffs() {
  const split = document.getElementById("diff-split").value;
  const mode = document.getElementById("diff-filter").value;
  const q = document.getElementById("diff-search").value.trim().toLowerCase();

  return DIFFS.filter((item) => {
    if (split !== "all" && item.split !== split) return false;
    if (q) {
      const hay = `${item.id} ${item.subject} ${item.ground_truth.policy_code} ${item.ground_truth.queue} ${item.category}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    const qOk = Boolean(item.models["qlora_qwen25_1.5b"]?.exact_match);
    const fOk = Boolean(item.models["frontier_qwen25_72b"]?.exact_match);
    const lOk = Boolean(item.models["frontier_llama33_70b"]?.exact_match);
    const bOk = Boolean(item.models["base_qwen25_1.5b"]?.exact_match);

    if (mode === "disagree") return !(qOk && fOk && lOk && bOk);
    if (mode === "qlora_ood_fail") return item.split === "ood" && !qOk;
    if (mode === "qlora_wins") return qOk && !fOk;
    if (mode === "frontier_wins") return fOk && !qOk;
    if (mode === "llama_errors") return !lOk;
    if (mode === "both_miss") return !qOk && !fOk;
    return true;
  });
}

function selectTicket(ticketId, updateHash = true) {
  SELECTED_TICKET_ID = ticketId;
  if (updateHash && ticketId) {
    try {
      window.history.replaceState(null, "", `#ticket=${encodeURIComponent(ticketId)}`);
    } catch (_) {
      /* ignore history restriction */
    }
  }
  const listEl = document.getElementById("ticket-list");
  if (listEl) {
    listEl.querySelectorAll(".ticket-item").forEach((el) => {
      const isSelected = el.dataset.id === ticketId;
      el.classList.toggle("active", isSelected);
      el.setAttribute("aria-selected", String(isSelected));
    });
  }
  renderTicketDetail();
}

function renderTicketList(autoSelect = true) {
  const items = filteredDiffs();
  const listEl = document.getElementById("ticket-list");
  document.getElementById("diff-count-label").textContent = `Showing ${items.length} of ${DIFFS.length} tickets`;

  if (!items.length) {
    listEl.innerHTML = `<div class="ticket-item"><p class="muted">No tickets match the current filter.</p></div>`;
    document.getElementById("ticket-detail").innerHTML = `<p class="muted">Adjust filters to inspect predictions.</p>`;
    return;
  }

  if (autoSelect && (!SELECTED_TICKET_ID || !items.some((i) => i.id === SELECTED_TICKET_ID))) {
    SELECTED_TICKET_ID = items[0].id;
  }

  listEl.innerHTML = items
    .map((item) => {
      const qOk = Boolean(item.models["qlora_qwen25_1.5b"]?.exact_match);
      const fOk = Boolean(item.models["frontier_qwen25_72b"]?.exact_match);
      const lOk = Boolean(item.models["frontier_llama33_70b"]?.exact_match);
      const hOk = Boolean(item.models["hybrid_qlora_plus_frontier"]?.exact_match);
      const active = item.id === SELECTED_TICKET_ID ? "active" : "";
      return `
        <div class="ticket-item ${active}" role="option" tabindex="0" aria-selected="${item.id === SELECTED_TICKET_ID}" data-id="${escapeHtml(item.id)}">
          <div class="ticket-item-top">
            <span><strong>${escapeHtml(item.id)}</strong> <span class="muted">${escapeHtml(item.ground_truth.policy_code)}</span></span>
            <span>
              <span class="badge ${qOk ? "badge-ok" : "badge-err"}" title="QLoRA 1.5B">Q</span>
              <span class="badge ${fOk ? "badge-ok" : "badge-err"}" title="Qwen2.5-72B">72</span>
              <span class="badge ${lOk ? "badge-ok" : "badge-err"}" title="Llama-3.3-70B">70</span>
              <span class="badge ${hOk ? "badge-violet" : "badge-err"}" title="Hybrid Router">H</span>
            </span>
          </div>
          <div class="ticket-item-subj">${escapeHtml(item.subject)}</div>
        </div>`;
    })
    .join("");

  const rowEls = Array.from(listEl.querySelectorAll(".ticket-item"));
  rowEls.forEach((el, idx) => {
    el.addEventListener("click", () => selectTicket(el.dataset.id));
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        selectTicket(el.dataset.id);
      } else if (ev.key === "ArrowDown" && idx + 1 < rowEls.length) {
        ev.preventDefault();
        rowEls[idx + 1].focus();
        selectTicket(rowEls[idx + 1].dataset.id);
      } else if (ev.key === "ArrowUp" && idx > 0) {
        ev.preventDefault();
        rowEls[idx - 1].focus();
        selectTicket(rowEls[idx - 1].dataset.id);
      }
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
    ? `<div class="ablation-note" style="margin-top:8px;"><strong>Explicit Runtime Policy Addendum (OOD):</strong> ${escapeHtml(item.runtime_addendum)}</div>`
    : "";

  const activeModels = MODEL_ORDER.filter((k) => item.models[k]);

  const fieldRows = STRUCTURED_FIELDS.map((field) => {
    const gtVal = String(gt[field]);
    const cells = activeModels
      .map((k) => {
        const m = item.models[k];
        const parsed = m.parsed || {};
        const predVal = m.json_valid ? String(parsed[field] ?? "—") : `ERR: ${m.parse_error || "invalid"}`;
        const ok = Boolean(m.field_matches && m.field_matches[field]);
        return `<td class="${ok ? "cell-ok" : "cell-err"}">${escapeHtml(predVal)}</td>`;
      })
      .join("");
    return `<tr><td><code>${escapeHtml(field)}</code></td><td class="cell-gt">${escapeHtml(gtVal)}</td>${cells}</tr>`;
  }).join("");

  const metaRow = (label, fn) =>
    `<tr><td><code>${escapeHtml(label)}</code></td><td class="muted">—</td>${activeModels
      .map((k) => `<td class="num">${fn(item.models[k])}</td>`)
      .join("")}</tr>`;

  const rawCards = activeModels
    .map((k) => {
      const m = item.models[k];
      const fb = m.fallback_triggered ? ` · fallback: ${escapeHtml(m.fallback_reason || "yes")}` : "";
      return `
        <details class="raw-card">
          <summary style="color:${MODEL_COLORS[k]}">
            ${escapeHtml(SHORT_NAMES[k])} — ${m.exact_match ? "EXACT" : escapeHtml(m.parse_error || "MISMATCH")}${fb}
          </summary>
          <pre>${escapeHtml(m.raw_output || "(empty)")}</pre>
        </details>`;
    })
    .join("");

  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div>
        <strong>${escapeHtml(item.id)} — ${escapeHtml(item.subject)}</strong>
        <div class="mono-sm" style="margin-top:2px;">Tags: ${escapeHtml((item.rule_tags || []).join(", ") || "—")}</div>
      </div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
        <span class="badge badge-info">${escapeHtml(item.split.toUpperCase())} | ${escapeHtml(item.region)}/${escapeHtml(item.tier)} | ${escapeHtml(item.category)}</span>
        <a class="btn btn-secondary" style="padding:4px 8px;font-size:11px;" href="#ticket=${encodeURIComponent(item.id)}">Permalink</a>
      </div>
    </div>
    ${addendumHtml}
    <div class="diff-matrix">
      <table>
        <thead>
          <tr>
            <th>Field</th>
            <th>Ground Truth</th>
            ${activeModels
              .map((k) => `<th style="color:${MODEL_COLORS[k]}">${escapeHtml(SHORT_NAMES[k])}</th>`)
              .join("")}
          </tr>
        </thead>
        <tbody>
          ${fieldRows}
          ${metaRow("exact_match", (m) => `<span class="badge ${m.exact_match ? "badge-ok" : "badge-err"}">${m.exact_match ? "PASS" : "FAIL"}</span>`)}
          ${metaRow("json / pii", (m) => `${m.json_valid ? "OK" : "ERR"} / ${m.pii_pass ? "Clean" : "Fail"}`)}
          ${metaRow("latency / tok", (m) => `${Number(m.latency_ms).toFixed(0)}ms · ${m.prompt_tokens}/${m.completion_tokens}`)}
        </tbody>
      </table>
    </div>
    <div class="raw-details-grid">${rawCards}</div>`;
}

function applyHashDeepLink() {
  const hash = window.location.hash || "";
  if (hash.startsWith("#ticket=")) {
    const tid = decodeURIComponent(hash.slice("#ticket=".length));
    if (DIFFS.some((d) => d.id === tid)) {
      const curItems = filteredDiffs();
      if (!curItems.some((d) => d.id === tid)) {
        document.getElementById("diff-split").value = "all";
        document.getElementById("diff-filter").value = "all";
        document.getElementById("diff-search").value = "";
        SELECTED_TICKET_ID = tid;
        renderTicketList(false);
      } else {
        selectTicket(tid, false);
      }
      const sec = document.getElementById("sec-inspector");
      if (sec) sec.scrollIntoView({ behavior: "smooth" });
    }
  }
}

/* ---------- Navigation Pill Active State ---------- */
function initNavHighlight() {
  const links = Array.from(document.querySelectorAll(".nav-pill"));
  links.forEach((lnk) => {
    lnk.addEventListener("click", () => {
      links.forEach((l) => l.classList.remove("active"));
      lnk.classList.add("active");
    });
  });
}

/* ---------- Bootstrap ---------- */
async function init() {
  initTheme();
  initNavHighlight();

  try {
    const [results, diffs] = await Promise.all([
      fetchStaticJson("./data/results.json"),
      fetchStaticJson("./data/diffs.json"),
    ]);
    RESULTS = results;
    DIFFS = Array.isArray(diffs) ? diffs : [];
  } catch (err) {
    const banner = document.getElementById("load-error");
    banner.textContent = `Could not load static benchmark data (./data/results.json & ./data/diffs.json): ${err.message}. Serve this directory over HTTP (e.g. CloudFront, FastAPI, or python3 -m http.server).`;
    banner.classList.remove("hidden");
    document.getElementById("provenance-note").textContent = "Failed to load ./data/results.json.";
    return;
  }

  if (!RESULTS || !RESULTS.models) {
    const banner = document.getElementById("load-error");
    banner.textContent = "Benchmark results file loaded but contains no model entries.";
    banner.classList.remove("hidden");
    return;
  }

  renderHeroAndKPIs(RESULTS);
  initFlowSection(RESULTS);
  renderParetoChart(RESULTS);
  renderPaybackSimulator(RESULTS);
  renderComparisonTable(RESULTS);
  renderFieldAccuracy(RESULTS);
  renderLossAndEconomics(RESULTS);
  renderFaultTable(RESULTS);
  renderTicketList(true);
  applyHashDeepLink();

  // Interactive listeners
  ["pareto-split", "pareto-x", "pareto-log-x", "pareto-zoom-y", "pareto-show-ci"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => renderParetoChart(RESULTS));
  });
  ["payback-mode", "payback-batch", "payback-inc-run1"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => renderPaybackSimulator(RESULTS));
  });
  document.getElementById("payback-slider").addEventListener("input", () => renderPaybackSimulator(RESULTS));
  document.getElementById("loss-log-y").addEventListener("change", () => renderLossAndEconomics(RESULTS));
  document.getElementById("diff-split").addEventListener("change", () => renderTicketList(true));
  document.getElementById("diff-filter").addEventListener("change", () => renderTicketList(true));
  document.getElementById("diff-search").addEventListener("input", () => renderTicketList(true));
  window.addEventListener("hashchange", applyHashDeepLink);
}

init();
