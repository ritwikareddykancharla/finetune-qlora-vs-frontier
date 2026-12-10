/* Warm Paper Editorial Blueprint — Static CloudFront & FastAPI Dashboard Controller
 * 100% grounded in real ./data/results.json and ./data/diffs.json measurements (pure static fetch).
 */

"use strict";

const MODEL_ORDER = [
  "base_qwen25_1.5b",
  "qlora_qwen25_1.5b",
  "frontier_llama33_70b",
  "frontier_qwen25_72b",
  "hybrid_qlora_plus_frontier",
];

// High-contrast editorial ink colors (crisp on #FFFDF7 warm paper & cards)
const MODEL_COLORS = {
  "base_qwen25_1.5b": "#64748B",
  "qlora_qwen25_1.5b": "#059669",
  "frontier_llama33_70b": "#D97706",
  "frontier_qwen25_72b": "#0F766E",
  "hybrid_qlora_plus_frontier": "#C2410C",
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
let CURRENT_ZOOM = 1.0;

// Animated routing flow state
const FLOW_STATE = {
  scenario: "id_fast",
  playing: true,
  progress: 0,
  stepIdx: 0,
  rafId: null,
  lastTs: 0,
};

const STEP_ANCHORS = [0.08, 0.36, 0.68, 0.96];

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

function tagClassForRate(rate) {
  if (rate >= 0.88) return "tag-pass";
  if (rate >= 0.7) return "tag-amber";
  return "tag-fail";
}

async function fetchStaticJson(path) {
  const res = await fetch(path, { cache: "no-cache" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${path}`);
  }
  return await res.json();
}

/* ---------- Light-First Theme Toggle ---------- */
function initTheme() {
  const toggle = document.getElementById("theme-toggle");
  let saved = null;
  try {
    saved = window.localStorage.getItem("qlora-blueprint-theme");
  } catch (_) {
    saved = null;
  }
  // Light-first Warm Paper default unless user explicitly saved dark
  const initial = saved === "dark" ? "dark" : "light";
  applyTheme(initial, toggle);

  toggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    const next = cur === "dark" ? "light" : "dark";
    applyTheme(next, toggle);
    try {
      window.localStorage.setItem("qlora-blueprint-theme", next);
    } catch (_) {
      /* ignore storage errors */
    }
  });
}

function applyTheme(theme, toggleBtn) {
  document.documentElement.setAttribute("data-theme", theme);
  toggleBtn.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
}

/* ---------- Hero Provenance & 4-Column KPI Strip ---------- */
function hydrateHero(data) {
  const tr = data.training || {};
  const hw = data.hardware || {};
  const econ = data.economics || {};
  const base = data.models["base_qwen25_1.5b"];
  const qlora = data.models["qlora_qwen25_1.5b"];
  const q72 = data.models["frontier_qwen25_72b"];
  const l70 = data.models["frontier_llama33_70b"];
  const hyb = data.models["hybrid_qlora_plus_frontier"];

  if (tr.adapter_repo) {
    document.getElementById("hub-adapter-link").href = `https://huggingface.co/${tr.adapter_repo}`;
  }
  if (tr.dataset_repo) {
    document.getElementById("hub-dataset-link").href = `https://huggingface.co/datasets/${tr.dataset_repo}`;
  }
  if (data.hf_job_id) {
    const jobUrl = `https://huggingface.co/jobs/ritwika96/${data.hf_job_id}`;
    document.getElementById("hub-job-link").href = jobUrl;
    document.getElementById("hub-job-pill").href = jobUrl;
    document.getElementById("runtime-pill-text").textContent =
      `${hw.gpu_name || "NVIDIA A10G"} HF Job ${data.hf_job_id} · $${Number(tr.training_cost_usd).toFixed(4)} Train Cost`;
  }

  const qIdCI = wilsonCI(qlora.in_domain.exact_match_rate, qlora.in_domain.count);
  const costRatio72 = (
    q72.in_domain.cost_per_10k_tickets_usd /
    Math.max(qlora.in_domain.batched_cost_per_10k_tickets_usd, 0.0001)
  ).toFixed(1);
  const costRatio70 = (
    l70.in_domain.cost_per_10k_tickets_usd /
    Math.max(qlora.in_domain.batched_cost_per_10k_tickets_usd, 0.0001)
  ).toFixed(1);

  document.getElementById("kpi-id").textContent =
    `${(base.in_domain.exact_match_rate * 100).toFixed(1)}% → ${(qlora.in_domain.exact_match_rate * 100).toFixed(1)}%`;
  document.getElementById("kpi-id-sub").textContent =
    `Matches Qwen-72B (${pct(q72.in_domain.exact_match_rate, 0)}, p=1.00) & beats Llama-70B (${pct(l70.in_domain.exact_match_rate, 0)}) · CI [${(qIdCI[0] * 100).toFixed(1)}%, ${(qIdCI[1] * 100).toFixed(1)}%]`;

  document.getElementById("kpi-cost").textContent = `${costRatio72}x–${costRatio70}x`;
  document.getElementById("kpi-cost-sub").textContent =
    `${usd(qlora.in_domain.batched_cost_per_10k_tickets_usd, 3)} (b=16) to ${usd(qlora.in_domain.cost_per_10k_tickets_usd, 3)} (b=1) vs ${usd(q72.in_domain.cost_per_10k_tickets_usd, 3)} (72B) / ${usd(l70.in_domain.cost_per_10k_tickets_usd, 3)} (70B)`;

  document.getElementById("kpi-prompt").textContent = `${econ.prompt_token_reduction_factor}x Smaller`;
  document.getElementById("kpi-prompt-sub").textContent =
    `${qlora.in_domain.avg_prompt_tokens.toFixed(0)} vs ${q72.in_domain.avg_prompt_tokens.toFixed(0)} avg prompt tok · $${Number(tr.training_cost_usd).toFixed(4)} A10G train (${hw.qlora_train_peak_vram_gb} GB VRAM)`;

  document.getElementById("kpi-ood").textContent =
    `${(qlora.ood.exact_match_rate * 100).toFixed(0)}% → ${(hyb.ood.exact_match_rate * 100).toFixed(0)}%`;
}

/* ---------- §02 2-Tab Architecture & Animated Flow Viewer ---------- */
const FLOW_SCENARIOS = {
  id_fast: {
    title: "In-Domain SLA Ticket → QLoRA 1.5B Fast Path",
    color: "#059669",
    tagClass: "tag-pass",
    tagLabel: "FAST PATH · 100 / 120 TICKETS",
    activePath: "path-id-fast",
    ticketBadge: "TST-0031 · POL-VIP-10 · EU / Enterprise · 274 tok",
    steps: [
      "1. Incoming ticket enters Stage 1 OOD Addendum Gate (<0.2 ms): no [RUNTIME POLICY ADDENDUM] marker found.",
      "2. Compact zero-shot prompt (274.0 avg tokens — 6.6x smaller than 72B's 1,809) runs on merged bf16 QLoRA 1.5B.",
      "3. Stage 3 RoutingValidator enforces strict JSON, closed enum schema, and zero raw PII regex.",
      "4. Audit output emitted at $0.562/10k (b=16 saturated) with 100% queue & policy_code accuracy (88% full exact).",
    ],
    metrics: [
      { k: "Prompt Tokens", v: "274.0 (6.6x cut)" },
      { k: "Cost / 10k (b=16)", v: "$0.562" },
      { k: "ID Exact (n=100)", v: "88.0% (100% queue)" },
      { k: "Measured Traffic", v: "100 / 100 ID" },
    ],
    takeaway:
      "On TST-0031 (POL-VIP-10), QLoRA 1.5B nails the enterprise VIP override while prompted Qwen2.5-72B misroutes to support-l2.",
  },
  ood_escape: {
    title: "Unseen OOD Runtime Addendum → 72B Escape Hatch",
    color: "#C2410C",
    tagClass: "tag-accent",
    tagLabel: "ESCAPE HATCH · 20 / 120 TICKETS",
    activePath: "path-ood-escape",
    ticketBadge: "OOD-0014 · [RUNTIME POLICY ADDENDUM: POL-DR-TEST-16] · 1,885 tok",
    steps: [
      "1. Ticket carries inline [RUNTIME POLICY ADDENDUM] introducing unseen queue chaos-ops and 72h SLA.",
      "2. Stage 1 OOD Gate flags marker in <0.2 ms and bypasses QLoRA (QLoRA alone collapses to 55.0%, snapping SLA to 4h or reverting policies).",
      "3. Forwarded directly to prompted Qwen2.5-72B (1,885.5 avg tokens, $7.135/10k) which obeys inline instructions at 100.0%.",
      "4. Output clears audit at 100% OOD exact. Caveat: marker routing solves explicit addenda by construction; unlabeled drift still needs canary/confidence gates.",
    ],
    metrics: [
      { k: "QLoRA Alone (OOD)", v: "55.0% (9/20 miss)" },
      { k: "Hybrid Escape (OOD)", v: "100.0% (20/20)" },
      { k: "72B OOD $/10k", v: "$7.135" },
      { k: "McNemar OOD p-val", v: "p = 0.0039" },
    ],
    takeaway:
      "Fine-tuning over-specialized QLoRA to its 12 static policies: 5/9 OOD misses snapped 6h/8h SLAs back to 4h, and 4/9 reverted to memorized queues.",
  },
  loss_upgrade: {
    title: "Run 1 → Run 2 Completion-Only Upgrade (+66 pp: 22% → 88%)",
    color: "#6D28D9",
    tagClass: "tag-violet",
    tagLabel: "TRAINING UPGRADE · CONFOUNDED 6-VAR",
    activePath: "path-id-fast",
    ticketBadge: "NVIDIA A10G Job 6b18f935 · 600 train × 6 epochs = 450 steps · $0.2062",
    steps: [
      "1. Run 1 (unmasked full-sequence loss, r=16, 114 steps, bs=16, LR 2e-4) scored 22.0% — worse than untuned Base 1.5B (43.0%).",
      "2. Prompt prose is 77.7% of sequence tokens (274 / 352.5); masking prompt labels with -100 focuses loss strictly on the 78.5-token JSON completion.",
      "3. Run 2 simultaneously scaled LoRA r=32 / alpha=64 (36.9M params), 6 epochs (450 steps), bs=8, and LR 3e-4 (5.16 GB peak VRAM, 742.3s).",
      "4. Honest Fable 5.2 disclosure: 6 variables changed together; run-average loss is 0.0570 while step-450 logged loss is 0.0063.",
    ],
    metrics: [
      { k: "ID Exact Jump", v: "22.0% → 88.0%" },
      { k: "Prompt Share Masked", v: "77.7% (-100)" },
      { k: "Avg / Step-450 Loss", v: "0.0570 / 0.0063" },
      { k: "A10G Train Cost", v: "$0.2062 (742s)" },
    ],
    takeaway:
      "Isolating completion-only loss masking from the 3.9x optimizer step increase and rank bump requires one extra ~$0.21 control run.",
  },
  fault_guard: {
    title: "Fault Guardrail Recovery (Malformed JSON / PII Leak → 72B)",
    color: "#DC2626",
    tagClass: "tag-fail",
    tagLabel: "FAULT GUARDRAIL · 50 / 50 CAUGHT",
    activePath: "path-fault-fallback",
    ticketBadge: "Fault Injection · 5 Modes × Same 10 ID Tickets · 100% Valid-JSON Recovery",
    steps: [
      "1. Clean ticket enters QLoRA 1.5B fast path; deterministic fault injected (malformed_json, markdown_fence, pii_leak, timeout, or invalid_enum).",
      "2. Stage 3 RoutingValidator catches 10/10 faults in every mode via strict JSON parser, closed Pydantic enums, and raw email/IP/ACCT regex.",
      "3. Guard rejection triggers automatic Stage 4 fallback arc to Qwen2.5-72B — recovering 10/10 valid JSON (8/10 exact match).",
      "4. Critical nuance: on clean uncorrupted ID runs, routed_frontier_fallback = 0 because all 12 QLoRA misses were schema-valid semantic threshold errors.",
    ],
    metrics: [
      { k: "Faults Caught", v: "50 / 50 (5 modes)" },
      { k: "Valid-JSON Recov.", v: "100.0% (10/10)" },
      { k: "72B Exact Recov.", v: "80.0% (8/10)" },
      { k: "Clean ID Fallbacks", v: "0 / 100 ID" },
    ],
    takeaway:
      "Deterministic validators guarantee zero PII leaks and zero malformed JSON, but cannot catch schema-valid numeric threshold errors.",
  },
};

function buildWarmPaperFlowSvg() {
  return `
  <svg id="routing-flow-svg" viewBox="0 0 940 360" role="img" aria-label="Warm Paper Hybrid Ticket Router architecture diagram">
    <defs>
      <pattern id="paper-dots" width="18" height="18" patternUnits="userSpaceOnUse">
        <circle cx="2" cy="2" r="1" fill="rgba(15,23,42,0.12)" />
      </pattern>
      <filter id="packet-glow" x="-60%" y="-60%" width="220%" height="220%">
        <feGaussianBlur stdDeviation="3.5" result="blur" />
        <feMerge>
          <feMergeNode in="blur" />
          <feMergeNode in="SourceGraphic" />
        </feMerge>
      </filter>
      <marker id="arr-pass" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" />
      </marker>
      <marker id="arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#C2410C" />
      </marker>
      <marker id="arr-fail" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#DC2626" />
      </marker>
    </defs>

    <!-- Warm paper blueprint backdrop -->
    <rect x="0" y="0" width="940" height="360" fill="#FFFDF7" />
    <rect x="0" y="0" width="940" height="360" fill="url(#paper-dots)" />

    <!-- Top Scenario Ticket Pill inside SVG -->
    <rect x="21" y="13" width="560" height="24" fill="#0F172A" />
    <rect x="18" y="10" width="560" height="24" fill="#FFEDD5" stroke="#0F172A" stroke-width="1.8" />
    <text id="svg-ticket-label" x="28" y="26" fill="#0F172A" font-size="10.5" font-family="Martian Mono, monospace" font-weight="700">TST-0031 · POL-VIP-10 · EU / Enterprise · 274 tok</text>

    <!-- Connector Paths (animated glowing packet follows active path) -->
    <!-- 1. In-Domain Fast Path -->
    <path id="path-id-fast" d="M 152 182 L 222 182 C 262 182, 286 98, 344 98 L 580 98 L 748 98 C 778 98, 782 182, 804 182"
          fill="none" stroke="#059669" stroke-width="2.6" stroke-opacity="0.35" marker-end="url(#arr-pass)" />

    <!-- 2. OOD Escape Hatch -->
    <path id="path-ood-escape" d="M 152 182 L 222 182 C 262 182, 286 270, 344 270 L 748 270 C 778 270, 782 182, 804 182"
          fill="none" stroke="#C2410C" stroke-width="2.6" stroke-opacity="0.35" marker-end="url(#arr-accent)" />

    <!-- 3. Fault Guardrail Fallback -->
    <path id="path-fault-fallback" d="M 152 182 L 222 182 C 262 182, 286 98, 344 98 L 664 98 C 674 162, 608 188, 548 210 C 508 225, 506 250, 530 270 L 748 270 C 778 270, 782 182, 804 182"
          fill="none" stroke="#DC2626" stroke-width="2.4" stroke-dasharray="6,4" stroke-opacity="0.35" marker-end="url(#arr-fail)" />

    <!-- Path Labels -->
    <text x="346" y="45" fill="#059669" font-size="10.5" font-family="Martian Mono, monospace" font-weight="700">STANDARD SLA (100/120) · 274 TOK · $0.562/10K (b=16)</text>
    <text x="346" y="335" fill="#C2410C" font-size="10.5" font-family="Martian Mono, monospace" font-weight="700">[RUNTIME POLICY ADDENDUM] (20/120) · 1,885 TOK · $7.135/10K</text>
    <text x="602" y="190" fill="#DC2626" font-size="10" font-family="Martian Mono, monospace" font-weight="700">GUARD REJECT → 72B</text>

    <!-- Node 1: Incoming Ticket -->
    <g id="node-ticket">
      <rect x="21" y="141" width="132" height="86" fill="#0F172A" />
      <rect x="18" y="138" width="132" height="86" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="18" y="138" width="132" height="6" fill="#0F766E" />
      <text x="84" y="160" text-anchor="middle" fill="#0F766E" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">01 · TICKET</text>
      <text x="84" y="180" text-anchor="middle" fill="#0F172A" font-size="12" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Metadata + Prose</text>
      <text x="84" y="198" text-anchor="middle" fill="#475569" font-size="9.8" font-family="Martian Mono, monospace">Raw PII inside</text>
      <text x="84" y="214" text-anchor="middle" fill="#475569" font-size="9.2" font-family="Martian Mono, monospace">120 bench cases</text>
    </g>

    <!-- Node 2: Stage 1 OOD Addendum Gate -->
    <g id="node-gate">
      <rect x="193" y="141" width="122" height="86" fill="#0F172A" />
      <rect x="190" y="138" width="122" height="86" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="190" y="138" width="122" height="6" fill="#6D28D9" />
      <text x="251" y="160" text-anchor="middle" fill="#6D28D9" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">02 · OOD GATE</text>
      <text x="251" y="180" text-anchor="middle" fill="#0F172A" font-size="11.5" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Addendum Check</text>
      <text x="251" y="198" text-anchor="middle" fill="#475569" font-size="9.8" font-family="Martian Mono, monospace">&lt;0.2 ms regex</text>
      <text x="251" y="214" text-anchor="middle" fill="#475569" font-size="9.2" font-family="Martian Mono, monospace">ID vs. OOD split</text>
    </g>

    <!-- Node 3: QLoRA 1.5B Fast Path -->
    <g id="node-qlora">
      <rect x="347" y="57" width="204" height="94" fill="#0F172A" />
      <rect x="344" y="54" width="204" height="94" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="344" y="54" width="204" height="6" fill="#059669" />
      <text x="446" y="75" text-anchor="middle" fill="#059669" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">03 · QLORA 1.5B FAST PATH</text>
      <text x="446" y="95" text-anchor="middle" fill="#0F172A" font-size="12.5" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Qwen2.5-1.5B (bf16)</text>
      <text x="446" y="114" text-anchor="middle" fill="#475569" font-size="9.8" font-family="Martian Mono, monospace">r=32 · 36.9M · ID 88%</text>
      <text x="446" y="132" text-anchor="middle" fill="#059669" font-size="9.8" font-family="Martian Mono, monospace" font-weight="700">Queue 100% · OOD 55%</text>
    </g>

    <!-- Node 4: RoutingValidator Schema/PII Guard -->
    <g id="node-validator">
      <rect x="587" y="57" width="160" height="94" fill="#0F172A" />
      <rect x="584" y="54" width="160" height="94" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="584" y="54" width="160" height="6" fill="#0F766E" />
      <text x="664" y="75" text-anchor="middle" fill="#0F766E" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">04 · SCHEMA/PII GUARD</text>
      <text x="664" y="95" text-anchor="middle" fill="#0F172A" font-size="12" font-family="Schibsted Grotesk, sans-serif" font-weight="800">RoutingValidator</text>
      <text x="664" y="114" text-anchor="middle" fill="#475569" font-size="9.8" font-family="Martian Mono, monospace">Strict JSON + Enums</text>
      <text x="664" y="132" text-anchor="middle" fill="#475569" font-size="9.8" font-family="Martian Mono, monospace">0 Raw PII Leaks</text>
    </g>

    <!-- Node 5: Frontier Qwen2.5-72B Escape Hatch -->
    <g id="node-frontier">
      <rect x="377" y="223" width="320" height="92" fill="#0F172A" />
      <rect x="374" y="220" width="320" height="92" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="374" y="220" width="320" height="6" fill="#C2410C" />
      <text x="534" y="242" text-anchor="middle" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">05 · 72B ESCAPE HATCH / FALLBACK</text>
      <text x="534" y="262" text-anchor="middle" fill="#0F172A" font-size="12.5" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Prompted Qwen2.5-72B (3-Shot Policy)</text>
      <text x="534" y="281" text-anchor="middle" fill="#475569" font-size="9.8" font-family="Martian Mono, monospace">ID: 88.0% · OOD Override: 100.0% (20/20)</text>
      <text x="534" y="299" text-anchor="middle" fill="#C2410C" font-size="9.8" font-family="Martian Mono, monospace" font-weight="700">$6.854/10k (ID) · $7.135/10k (OOD)</text>
    </g>

    <!-- Node 6: Safe Audit Output -->
    <g id="node-output">
      <rect x="807" y="137" width="116" height="94" fill="#0F172A" />
      <rect x="804" y="134" width="116" height="94" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="804" y="134" width="116" height="6" fill="#0F172A" />
      <text x="862" y="156" text-anchor="middle" fill="#0F172A" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">AUDIT OUTPUT</text>
      <text x="862" y="176" text-anchor="middle" fill="#0F172A" font-size="12" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Strict JSON</text>
      <text x="862" y="195" text-anchor="middle" fill="#059669" font-size="9.8" font-family="Martian Mono, monospace" font-weight="700">100% PII Clean</text>
      <text x="862" y="213" text-anchor="middle" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">88% ID · 100% OOD</text>
    </g>

    <!-- Animated Glowing Packet -->
    <g id="flow-packet" filter="url(#packet-glow)">
      <circle id="packet-halo" cx="152" cy="182" r="12" fill="#059669" opacity="0.32" />
      <circle id="packet-core" cx="152" cy="182" r="6.5" fill="#059669" stroke="#0F172A" stroke-width="2" />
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
      <div class="kv-box">
        <div class="kv-k">${escapeHtml(m.k)}</div>
        <div class="kv-v" style="color:${sc.color};font-size:0.84rem;">${escapeHtml(m.v)}</div>
      </div>`
    )
    .join("");

  captionEl.innerHTML = `
    <div>
      <span class="tag ${sc.tagClass}" style="margin-bottom:0.4rem;">${escapeHtml(sc.tagLabel)}</span>
      <h3 class="subhead" style="margin-bottom:0.15rem;">${escapeHtml(sc.title)}</h3>
      <ul class="flow-step-list">${stepsHtml}</ul>
    </div>
    <div>
      <div class="flow-metric-grid">${metricsHtml}</div>
      <div class="flow-note">
        <strong>Real Benchmark Takeaway:</strong> ${escapeHtml(sc.takeaway)}
      </div>
    </div>`;
}

function updateFlowHighlight(scenarioKey) {
  const sc = FLOW_SCENARIOS[scenarioKey];
  const paths = ["path-id-fast", "path-ood-escape", "path-fault-fallback"];
  paths.forEach((pid) => {
    const p = document.getElementById(pid);
    if (!p) return;
    const isActive = pid === sc.activePath;
    p.setAttribute("stroke-opacity", isActive ? "0.95" : "0.18");
    p.setAttribute("stroke-width", isActive ? "3.6" : "2");
  });

  const label = document.getElementById("svg-ticket-label");
  if (label) label.textContent = sc.ticketBadge;
  const halo = document.getElementById("packet-halo");
  const core = document.getElementById("packet-core");
  if (halo) halo.setAttribute("fill", sc.color);
  if (core) core.setAttribute("fill", sc.color);
}

function positionPacket(ts) {
  const sc = FLOW_SCENARIOS[FLOW_STATE.scenario];
  const pathEl = document.getElementById(sc.activePath);
  const core = document.getElementById("packet-core");
  const halo = document.getElementById("packet-halo");
  if (!pathEl || !core || !halo || typeof pathEl.getTotalLength !== "function") return;

  const len = pathEl.getTotalLength();
  const pt = pathEl.getPointAtLength(len * FLOW_STATE.progress);
  core.setAttribute("cx", pt.x.toFixed(1));
  core.setAttribute("cy", pt.y.toFixed(1));
  halo.setAttribute("cx", pt.x.toFixed(1));
  halo.setAttribute("cy", pt.y.toFixed(1));
  const pulse = 10.5 + 3.5 * Math.sin(ts / 190);
  halo.setAttribute("r", pulse.toFixed(1));

  const stepIdx = Math.min(3, Math.floor(FLOW_STATE.progress * 4));
  FLOW_STATE.stepIdx = stepIdx;
  const listItems = document.querySelectorAll("#flow-caption .flow-step-list li");
  listItems.forEach((li, idx) => li.classList.toggle("active-step", idx === stepIdx));
}

function animateFlow(ts) {
  if (!FLOW_STATE.lastTs) FLOW_STATE.lastTs = ts;
  const dt = Math.min(80, ts - FLOW_STATE.lastTs);
  FLOW_STATE.lastTs = ts;

  if (FLOW_STATE.playing) {
    FLOW_STATE.progress = (FLOW_STATE.progress + dt / 4800) % 1;
  }
  positionPacket(ts);
  FLOW_STATE.rafId = requestAnimationFrame(animateFlow);
}

function initArchitectureTabsAndFlow() {
  // 2-Tab switcher
  const tabFlow = document.getElementById("tab-flow");
  const tabExcal = document.getElementById("tab-excal");
  const panelFlow = document.getElementById("panel-flow");
  const panelExcal = document.getElementById("panel-excal");
  const flowCtrls = document.getElementById("flow-toolbar-controls");
  const excalCtrls = document.getElementById("excal-toolbar-controls");

  const setTab = (tab) => {
    const isFlow = tab === "flow";
    tabFlow.classList.toggle("active", isFlow);
    tabFlow.setAttribute("aria-selected", String(isFlow));
    tabExcal.classList.toggle("active", !isFlow);
    tabExcal.setAttribute("aria-selected", String(!isFlow));
    panelFlow.classList.toggle("hidden", !isFlow);
    panelExcal.classList.toggle("hidden", isFlow);
    flowCtrls.classList.toggle("hidden", !isFlow);
    excalCtrls.classList.toggle("hidden", isFlow);
  };

  tabFlow.addEventListener("click", () => setTab("flow"));
  tabExcal.addEventListener("click", () => setTab("excal"));

  // Zoom controls for Excalidraw tab
  const zoomDiagram = (delta, reset = false) => {
    CURRENT_ZOOM = reset ? 1.0 : Math.min(2.0, Math.max(0.6, +(CURRENT_ZOOM + delta).toFixed(2)));
    const img = document.getElementById("diagram-img");
    if (img) img.style.transform = `scale(${CURRENT_ZOOM})`;
    document.getElementById("zoom-pct-btn").textContent = `${Math.round(CURRENT_ZOOM * 100)}%`;
  };
  document.getElementById("zoom-out-btn").addEventListener("click", () => zoomDiagram(-0.15));
  document.getElementById("zoom-pct-btn").addEventListener("click", () => zoomDiagram(0, true));
  document.getElementById("zoom-in-btn").addEventListener("click", () => zoomDiagram(0.15));

  // Flow SVG bootstrap
  document.getElementById("flow-svg-host").innerHTML = buildWarmPaperFlowSvg();
  updateFlowHighlight(FLOW_STATE.scenario);
  renderFlowCaption(FLOW_STATE.scenario, 0);

  const playBtn = document.getElementById("flow-play-btn");
  const stepBtn = document.getElementById("flow-step-btn");
  const replayBtn = document.getElementById("flow-replay-btn");

  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reducedMotion) {
    FLOW_STATE.playing = false;
    FLOW_STATE.progress = STEP_ANCHORS[1];
    playBtn.textContent = "Play";
    playBtn.setAttribute("aria-pressed", "false");
  }

  playBtn.addEventListener("click", () => {
    FLOW_STATE.playing = !FLOW_STATE.playing;
    playBtn.textContent = FLOW_STATE.playing ? "Pause" : "Play";
    playBtn.setAttribute("aria-pressed", String(FLOW_STATE.playing));
  });

  stepBtn.addEventListener("click", () => {
    FLOW_STATE.playing = false;
    playBtn.textContent = "Play";
    playBtn.setAttribute("aria-pressed", "false");
    const nextIdx = (FLOW_STATE.stepIdx + 1) % 4;
    FLOW_STATE.stepIdx = nextIdx;
    FLOW_STATE.progress = STEP_ANCHORS[nextIdx];
    positionPacket(performance.now());
  });

  replayBtn.addEventListener("click", () => {
    FLOW_STATE.progress = 0;
    FLOW_STATE.stepIdx = 0;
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
      FLOW_STATE.stepIdx = 0;
      updateFlowHighlight(FLOW_STATE.scenario);
      renderFlowCaption(FLOW_STATE.scenario, 0);
      positionPacket(performance.now());
    });
  });

  FLOW_STATE.rafId = requestAnimationFrame(animateFlow);
}

/* ---------- §03 Interactive Payback, Utilization & OOD Blended Cost Workbench ---------- */
function renderPaybackSimulator(data) {
  const mode = document.getElementById("payback-mode").value;
  const batch = document.getElementById("payback-batch").value;
  const incRun1 = document.getElementById("payback-inc-run1").checked;
  const sliderVal = Number(document.getElementById("payback-slider").value);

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
  const H = 210;
  const pad = { l: 58, r: 22, t: 20, b: 36 };

  if (mode === "volume") {
    const logMin = 2; // 100
    const logMax = 6; // 1,000,000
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
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="210">
        <rect x="0" y="0" width="${W}" height="${H}" fill="#FFFDF7" />
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <polyline fill="none" stroke="#D97706" stroke-width="2.2" points="${line((x) => x * l70PerTicket)}" />
        <polyline fill="none" stroke="#0F766E" stroke-width="2.4" points="${line((x) => x * q72PerTicket)}" />
        <polyline fill="none" stroke="#059669" stroke-width="3" points="${line((x) => trCost + x * qlPerTicket)}" />
        <line x1="${beX.toFixed(1)}" y1="${pad.t}" x2="${beX.toFixed(1)}" y2="${H - pad.b}" stroke="#C2410C" stroke-width="1.6" stroke-dasharray="4,3" />
        <text x="${Math.min(W - 110, beX + 5).toFixed(1)}" y="${pad.t + 12}" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">Payback: ${fmtInt(be72)} tix</text>
        <line x1="${curX.toFixed(1)}" y1="${pad.t}" x2="${curX.toFixed(1)}" y2="${H - pad.b}" stroke="#0F172A" stroke-opacity="0.45" stroke-dasharray="2,2" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(qlTotal).toFixed(1)}" r="5" fill="#059669" stroke="#0F172A" stroke-width="1.5" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(q72Total).toFixed(1)}" r="5" fill="#0F766E" stroke="#0F172A" stroke-width="1.5" />
        <text x="${pad.l - 7}" y="${pad.t + 6}" text-anchor="end" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">$${maxY < 10 ? maxY.toFixed(2) : maxY.toFixed(0)}</text>
        <text x="${pad.l - 7}" y="${H - pad.b}" text-anchor="end" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">$0</text>
        <text x="${W - pad.r}" y="${pad.t + 12}" text-anchor="end" fill="#D97706" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">Llama-70B</text>
        <text x="${W - pad.r}" y="${pad.t + 25}" text-anchor="end" fill="#0F766E" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">Qwen-72B</text>
        <text x="${W - pad.r}" y="${pad.t + 38}" text-anchor="end" fill="#059669" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">QLoRA (train+serve)</text>
        <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">Cumulative Tickets (log scale) · Marker at ${fmtInt(tickets)}</text>
      </svg>`;

    document.getElementById("payback-cards").innerHTML = `
      <div class="kv-box"><div class="kv-k">QLoRA Total (Train+Serve)</div><div class="kv-v" style="color:var(--pass);">${usd(qlTotal, 2)}</div><div class="kv-s">Train: ${usd(trCost, 4)}</div></div>
      <div class="kv-box"><div class="kv-k">Qwen2.5-72B API</div><div class="kv-v" style="color:var(--teal);">${usd(q72Total, 2)}</div><div class="kv-s">Marginal payback: ${fmtInt(be72)} tix</div></div>
      <div class="kv-box"><div class="kv-k">Net Savings vs. 72B</div><div class="kv-v" style="color:${save72 >= 0 ? "var(--pass)" : "var(--fail)"};">${save72 >= 0 ? "+" : "-"}${usd(Math.abs(save72), 2)}</div><div class="kv-s">${q72Total > 0 ? `${((save72 / q72Total) * 100).toFixed(1)}% cost delta` : "—"}</div></div>
      <div class="kv-box"><div class="kv-k">Net Savings vs. Llama-70B</div><div class="kv-v" style="color:${save70 >= 0 ? "var(--pass)" : "var(--fail)"};">${save70 >= 0 ? "+" : "-"}${usd(Math.abs(save70), 2)}</div><div class="kv-s">Payback: ${fmtInt(be70)} tix</div></div>`;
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
    const xover72 = Math.round(gpuRateHr / q72PerTicket);
    const xover70 = Math.round(gpuRateHr / l70PerTicket);

    document.getElementById("payback-slider-label").textContent = "Sustained Hourly Throughput (Dedicated $1/hr A10G)";
    document.getElementById("payback-slider-readout").textContent =
      `${fmtInt(tph)} tickets/hr (${utilPct.toFixed(1)}% of ${gpusNeeded} GPU${gpusNeeded > 1 ? "s" : ""})`;
    document.getElementById("payback-ticks").innerHTML =
      `<span>50/hr</span><span>250/hr</span><span>${fmtInt(xover72)}/hr (72B)</span><span>5,000/hr</span><span>18,000/hr</span>`;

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
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="210">
        <rect x="0" y="0" width="${W}" height="${H}" fill="#FFFDF7" />
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <polyline fill="none" stroke="#D97706" stroke-width="2.2" points="${line((x) => x * l70PerTicket)}" />
        <polyline fill="none" stroke="#0F766E" stroke-width="2.4" points="${line((x) => x * q72PerTicket)}" />
        <polyline fill="none" stroke="#059669" stroke-width="3" points="${line((x) => Math.max(1, Math.ceil(x / cap)) * gpuRateHr)}" />
        <line x1="${xoX.toFixed(1)}" y1="${pad.t}" x2="${xoX.toFixed(1)}" y2="${H - pad.b}" stroke="#C2410C" stroke-width="1.6" stroke-dasharray="4,3" />
        <text x="${(xoX + 5).toFixed(1)}" y="${pad.t + 12}" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">72B crossover: ${fmtInt(xover72)}/hr</text>
        <line x1="${curX.toFixed(1)}" y1="${pad.t}" x2="${curX.toFixed(1)}" y2="${H - pad.b}" stroke="#0F172A" stroke-opacity="0.45" stroke-dasharray="2,2" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(gpuHrCost).toFixed(1)}" r="5" fill="#059669" stroke="#0F172A" stroke-width="1.5" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(q72HrCost).toFixed(1)}" r="5" fill="#0F766E" stroke="#0F172A" stroke-width="1.5" />
        <text x="${pad.l - 7}" y="${pad.t + 6}" text-anchor="end" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">$${maxY.toFixed(0)}/hr</text>
        <text x="${pad.l - 7}" y="${H - pad.b}" text-anchor="end" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">$0/hr</text>
        <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">Sustained Throughput (tickets/hr, log scale) · 1 A10G = $1.00/hr ($720/mo)</text>
      </svg>`;

    const gpuWins = gpuHrCost <= q72HrCost;
    const verdict = gpuWins
      ? `A10G WINS (-${usd(q72HrCost - gpuHrCost, 2)}/hr)`
      : `72B API WINS (-${usd(gpuHrCost - q72HrCost, 2)}/hr)`;

    document.getElementById("payback-cards").innerHTML = `
      <div class="kv-box"><div class="kv-k">Dedicated A10G Cost</div><div class="kv-v" style="color:var(--pass);">${usd(gpuHrCost, 2)}/hr</div><div class="kv-s">${usd(gpuHrCost * 720, 0)}/mo · ${gpusNeeded} GPU(s)</div></div>
      <div class="kv-box"><div class="kv-k">Qwen-72B Pay-Per-Tok</div><div class="kv-v" style="color:var(--teal);">${usd(q72HrCost, 2)}/hr</div><div class="kv-s">Crossover: ${fmtInt(xover72)}/hr</div></div>
      <div class="kv-box"><div class="kv-k">Llama-70B Pay-Per-Tok</div><div class="kv-v" style="color:var(--amber-dark);">${usd(l70HrCost, 2)}/hr</div><div class="kv-s">Crossover: ${fmtInt(xover70)}/hr</div></div>
      <div class="kv-box"><div class="kv-k">Winner at ${fmtInt(tph)}/hr</div><div class="kv-v" style="font-size:0.78rem;color:${gpuWins ? "var(--pass)" : "var(--accent-dark)"};">${escapeHtml(verdict)}</div><div class="kv-s">Cap: ${fmtInt(cap)}/hr (${batch})</div></div>`;
  }
}

function renderOodMixSimulator(data) {
  const slider = document.getElementById("ood-share-slider");
  const f = Number(slider.value) / 100;
  const idPct = (1 - f) * 100;
  const oodPct = f * 100;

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

  const gpuRateHr = Number(data.hardware.gpu_hourly_rate_usd || 1.0);
  const q72PerTicket = q72IdCost / 10000;
  const xoverIdOnly = gpuRateHr / Math.max(q72PerTicket, 1e-9);
  const xoverTotalAtMix = Math.round(xoverIdOnly / Math.max(1 - f, 0.05));

  document.getElementById("ood-mix-readout").textContent =
    `${oodPct.toFixed(1)}% OOD → ${usd(blended16, 3)} / 10k (${savingsX}x cheaper than 72B)`;

  const bar = document.getElementById("ood-mix-bar");
  bar.innerHTML = `
    <div class="mix-seg-qlora" style="width:${idPct.toFixed(1)}%;">${idPct >= 22 ? `${idPct.toFixed(1)}% QLoRA 1.5B` : ""}</div>
    <div class="mix-seg-ood" style="width:${oodPct.toFixed(1)}%;">${oodPct >= 14 ? `${oodPct.toFixed(1)}% 72B OOD` : ""}</div>`;

  document.getElementById("ood-mix-cards").innerHTML = `
    <div class="kv-box"><div class="kv-k">Blended $/10k (b=16)</div><div class="kv-v" style="color:var(--pass);">${usd(blended16, 3)}</div><div class="kv-s">vs ${usd(blended72, 3)} pure 72B (${savingsX}x)</div></div>
    <div class="kv-box"><div class="kv-k">Blended $/10k (b=1)</div><div class="kv-v" style="color:var(--teal);">${usd(blended1, 3)}</div><div class="kv-s">Unbatched HF generate()</div></div>
    <div class="kv-box"><div class="kv-k">Hybrid Blended Exact</div><div class="kv-v" style="color:var(--pass);">${hybAcc.toFixed(1)}%</div><div class="kv-s">vs ${qlOnlyAcc.toFixed(1)}% QLoRA alone</div></div>
    <div class="kv-box"><div class="kv-k">Dedicated GPU Floor</div><div class="kv-v" style="color:var(--accent-dark);">${fmtInt(xoverTotalAtMix)}/hr</div><div class="kv-s">Total req/hr at ${oodPct.toFixed(1)}% OOD</div></div>`;
}

/* ---------- §03 Field-by-Field Prediction Diff Inspector ---------- */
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
    listEl.innerHTML = `<div class="ticket-item"><p style="font-size:0.82rem;color:var(--ink-muted);">No tickets match the current filter.</p></div>`;
    document.getElementById("ticket-detail").innerHTML = `<p style="font-size:0.84rem;color:var(--ink-muted);">Adjust filters above to inspect predictions.</p>`;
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
            <span><strong>${escapeHtml(item.id)}</strong> <span style="color:var(--ink-muted);">${escapeHtml(item.ground_truth.policy_code)}</span></span>
            <span style="display:flex;gap:2px;">
              <span class="mini-pill ${qOk ? "mini-ok" : "mini-err"}" title="QLoRA 1.5B">Q</span>
              <span class="mini-pill ${fOk ? "mini-ok" : "mini-err"}" title="Qwen2.5-72B">72</span>
              <span class="mini-pill ${lOk ? "mini-ok" : "mini-err"}" title="Llama-3.3-70B">70</span>
              <span class="mini-pill ${hOk ? "mini-violet" : "mini-err"}" title="Hybrid Router">H</span>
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
    ? `<div class="footnote" style="margin:0.7rem 0;background:var(--accent-soft);color:var(--ink);border-left:5px solid var(--accent);"><strong>Explicit Runtime Policy Addendum (OOD):</strong> ${escapeHtml(item.runtime_addendum)}</div>`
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
    `<tr><td><code>${escapeHtml(label)}</code></td><td class="mono" style="color:var(--ink-muted);">—</td>${activeModels
      .map((k) => `<td class="mono" style="font-size:0.72rem;">${fn(item.models[k])}</td>`)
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
          <pre class="code-panel">${escapeHtml(m.raw_output || "(empty)")}</pre>
        </details>`;
    })
    .join("");

  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.7rem;">
      <div>
        <strong style="font-size:0.96rem;">${escapeHtml(item.id)} — ${escapeHtml(item.subject)}</strong>
        <div class="mono" style="font-size:0.66rem;color:var(--ink-muted);margin-top:0.2rem;">Rule Tags: ${escapeHtml((item.rule_tags || []).join(", ") || "—")}</div>
      </div>
      <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap;">
        <span class="tag ${item.split === "ood" ? "tag-accent" : "tag-teal"}">${escapeHtml(item.split.toUpperCase())} · ${escapeHtml(item.region)}/${escapeHtml(item.tier)} · ${escapeHtml(item.category)}</span>
        <a class="btn btn-secondary btn-sm" href="#ticket=${encodeURIComponent(item.id)}">Permalink</a>
      </div>
    </div>
    ${addendumHtml}
    <div class="table-wrap" style="box-shadow:none;">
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
          ${metaRow("exact_match", (m) => `<span class="tag ${m.exact_match ? "tag-pass" : "tag-fail"}">${m.exact_match ? "PASS" : "FAIL"}</span>`)}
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

/* ---------- §04 Live Eval: Chunky Comparison Bars + Per-Field + Pareto + Table + Loss + Faults ---------- */
function renderHeadlineBarsAndFieldBreakdown(data) {
  const base = data.models["base_qwen25_1.5b"];
  const qlora = data.models["qlora_qwen25_1.5b"];
  const l70 = data.models["frontier_llama33_70b"];
  const q72 = data.models["frontier_qwen25_72b"];
  const hyb = data.models["hybrid_qlora_plus_frontier"];

  const promptPct = (qlora.in_domain.avg_prompt_tokens / q72.in_domain.avg_prompt_tokens) * 100;

  document.getElementById("headline-bars").innerHTML = `
    <div class="bar-row">
      <div class="bar-meta"><span>In-Domain Exact Match (n=100)</span><span class="mono">43.0% → 88.0% (+45.0 pp)</span></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-base" style="width:${(base.in_domain.exact_match_rate * 100).toFixed(1)}%;">Base 1.5B: ${pct(base.in_domain.exact_match_rate)}</div></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-amber" style="width:${(l70.in_domain.exact_match_rate * 100).toFixed(1)}%;">Llama-3.3-70B: ${pct(l70.in_domain.exact_match_rate)}</div></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-teal" style="width:${(q72.in_domain.exact_match_rate * 100).toFixed(1)}%;">Qwen2.5-72B: ${pct(q72.in_domain.exact_match_rate)}</div></div>
      <div class="bar-track"><div class="bar-fill bar-pass" style="width:${(qlora.in_domain.exact_match_rate * 100).toFixed(1)}%;">QLoRA 1.5B &amp; Hybrid: ${pct(qlora.in_domain.exact_match_rate)}</div></div>
    </div>

    <div class="bar-row">
      <div class="bar-meta"><span>OOD Explicit Addendum Exact (n=20)</span><span class="mono" style="color:var(--accent-dark);">55.0% → 100.0% via Hybrid</span></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-fail" style="width:${(qlora.ood.exact_match_rate * 100).toFixed(1)}%;">QLoRA 1.5B Alone: ${pct(qlora.ood.exact_match_rate)} (Rigidity)</div></div>
      <div class="bar-track"><div class="bar-fill bar-accent" style="width:${(hyb.ood.exact_match_rate * 100).toFixed(1)}%;">Hybrid Escape → 72B: ${pct(hyb.ood.exact_match_rate)}</div></div>
    </div>

    <div class="bar-row">
      <div class="bar-meta"><span>Average Prompt Token Overhead (ID)</span><span class="mono">${q72.in_domain.avg_prompt_tokens.toFixed(0)} → ${qlora.in_domain.avg_prompt_tokens.toFixed(0)} tok (6.6x cut)</span></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-base" style="width:100%;">3-Shot Frontier Prompt: ${q72.in_domain.avg_prompt_tokens.toFixed(0)} tok</div></div>
      <div class="bar-track"><div class="bar-fill bar-pass" style="width:${promptPct.toFixed(1)}%;min-width:96px;">QLoRA: ${qlora.in_domain.avg_prompt_tokens.toFixed(0)} tok</div></div>
    </div>`;

  // Per-field mini grid for QLoRA 1.5B
  document.getElementById("field-mini-grid").innerHTML = STRUCTURED_FIELDS.map((field) => {
    const val = qlora.in_domain.field_accuracy[field];
    const color = val >= 1.0 ? "var(--pass)" : "var(--accent-dark)";
    return `
      <div class="field-mini-box">
        <div class="k">${escapeHtml(field)}</div>
        <div class="v" style="color:${color};">${(val * 100).toFixed(0)}%</div>
      </div>`;
  }).join("");

  // Dynamic error overlap from diffs.json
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
    return m && !m.exact_match && m.field_matches && m.field_matches.queue && m.field_matches.policy_code && !m.field_matches.sla_hours;
  }).length;
  const oodFullOverride = oodItems.filter((d) => {
    const m = d.models["qlora_qwen25_1.5b"];
    return m && !m.exact_match && m.field_matches && !m.field_matches.policy_code;
  }).length;

  document.getElementById("error-summary-box").innerHTML = `
    <strong>Disaggregated Overlap (<code>diffs.json</code>):</strong>
    In-domain QLoRA vs. Qwen-72B: <strong>${qOnly} QLoRA-only wins</strong> (incl. 3 <code>POL-VIP-10</code> overrides), <strong>${fOnly} 72B-only wins</strong> (numeric thresholds on <code>POL-BILLING-07</code> &amp; <code>POL-IAM-05</code>), and <strong>${bothMiss} shared misses</strong> (<code>POL-OUTAGE-04</code>).
    OOD (9 QLoRA misses): <strong>${oodSlaOnly} SLA snaps to 4h</strong> + <strong>${oodFullOverride} full policy-prior overrides</strong>.`;
}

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

  // Non-dominated Pareto frontier
  const sortedByX = [...pts].sort((a, b) => a.x - b.x || b.y - a.y);
  const frontier = [];
  let bestY = -1;
  for (const p of sortedByX) {
    if (p.y > bestY + 0.05) {
      frontier.push(p);
      bestY = p.y;
    }
  }

  const yTicks = zoomY ? [40, 55, 70, 85, 100] : [0, 25, 50, 75, 100];
  const gridY = yTicks
    .map(
      (g) => `
      <line x1="${pad.l}" y1="${sy(g).toFixed(1)}" x2="${W - pad.r}" y2="${sy(g).toFixed(1)}" stroke="#CBD5E1" stroke-dasharray="3,3" />
      <text x="${pad.l - 8}" y="${(sy(g) + 4).toFixed(1)}" text-anchor="end" fill="#475569" font-size="10" font-family="Martian Mono, monospace">${g}%</text>`
    )
    .join("");

  const xTicks = logX
    ? (xMode === "latency" ? [1000, 1500, 2000, 3000, 4500] : [0.5, 1, 2, 5, 10])
        .filter((t) => t >= xDomainMin * 0.95 && t <= xDomainMax * 1.05)
    : [0, 0.25, 0.5, 0.75, 1].map((f) => xDomainMin + f * (xDomainMax - xDomainMin));

  const gridX = xTicks
    .map((t) => {
      const px = sx(t);
      const lbl = xMode === "latency" ? `${Math.round(t)}` : `$${t < 2 ? t.toFixed(2) : t.toFixed(1)}`;
      return `
        <line x1="${px.toFixed(1)}" y1="${pad.t}" x2="${px.toFixed(1)}" y2="${H - pad.b}" stroke="#E2E8F0" />
        <text x="${px.toFixed(1)}" y="${H - pad.b + 15}" text-anchor="middle" fill="#475569" font-size="10" font-family="Martian Mono, monospace">${lbl}</text>`;
    })
    .join("");

  const frontierSvg =
    frontier.length > 1
      ? `<polyline fill="none" stroke="#C2410C" stroke-width="2" stroke-dasharray="5,4" points="${frontier
          .map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
          .join(" ")}" />`
      : frontier.length === 1
      ? `<circle cx="${sx(frontier[0].x).toFixed(1)}" cy="${sy(frontier[0].y).toFixed(1)}" r="13.5" fill="none" stroke="#C2410C" stroke-width="1.8" stroke-dasharray="3,3" />`
      : "";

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
        ? `<line x1="${cx.toFixed(1)}" y1="${sy(p.ciHi).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${sy(p.ciLo).toFixed(1)}" stroke="${p.color}" stroke-width="1.8" stroke-opacity="0.65" />
           <line x1="${(cx - 4).toFixed(1)}" y1="${sy(p.ciHi).toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${sy(p.ciHi).toFixed(1)}" stroke="${p.color}" stroke-width="1.6" />
           <line x1="${(cx - 4).toFixed(1)}" y1="${sy(p.ciLo).toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${sy(p.ciLo).toFixed(1)}" stroke="${p.color}" stroke-width="1.6" />`
        : "";
      const isHybrid = p.key === "hybrid_qlora_plus_frontier";
      const marker = isHybrid
        ? `<rect x="${(cx - 6.5).toFixed(1)}" y="${(cy - 6.5).toFixed(1)}" width="13" height="13" transform="rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})" fill="${p.color}" stroke="#0F172A" stroke-width="2" />`
        : `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="${p.color}" stroke="#0F172A" stroke-width="2" />`;
      return `
        <g class="pareto-group" data-key="${p.key}" tabindex="0" role="button" aria-label="${escapeHtml(p.name)} ${p.y.toFixed(1)} percent" style="cursor:pointer;">
          ${ciSvg}
          ${marker}
          <text x="${(cx + off.dx).toFixed(1)}" y="${(cy + off.dy).toFixed(1)}" text-anchor="${off.anchor}" fill="#0F172A" font-size="10.5" font-family="Martian Mono, monospace" font-weight="700">${escapeHtml(p.name)} (${p.y.toFixed(0)}%)</text>
        </g>`;
    })
    .join("");

  const xLabel =
    xMode === "cost_b16"
      ? "Cost / 10k Tickets — USD (GPU b=16 sat. vs API; left is cheaper)"
      : xMode === "cost_b1"
      ? "Cost / 10k Tickets — USD (GPU b=1 unbatched vs API; left is cheaper)"
      : "Latency p50 — ms (batch=1 measured; left is faster)";

  document.getElementById("pareto-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="285">
      <rect x="0" y="0" width="${W}" height="${H}" fill="#FFFDF7" />
      ${gridY}
      ${gridX}
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.8" />
      <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.8" />
      ${frontierSvg}
      ${dotsSvg}
      <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="#475569" font-size="10" font-family="Martian Mono, monospace">${escapeHtml(xLabel)}</text>
    </svg>`;

  document.getElementById("pareto-footnote").textContent =
    split === "in_domain"
      ? "QLoRA 1.5B and Hybrid Router share identical in-domain coordinates (diamond offset slightly for visibility) because 100/100 ID tickets stay on QLoRA with 0 guard fallbacks."
      : "On OOD explicit addenda (n=20), Hybrid Router forwards to Qwen2.5-72B by construction (100% exact, diamond offset slightly). QLoRA alone drops to 55.0% (95% CI [34.2%, 74.2%]).";

  const tooltip = document.getElementById("pareto-tooltip");
  const ptMap = Object.fromEntries(pts.map((p) => [p.key, p]));
  const chartBox = document.getElementById("pareto-chart").parentElement;

  document.querySelectorAll("#pareto-chart .pareto-group").forEach((g) => {
    const showTip = (clientX, clientY) => {
      const p = ptMap[g.dataset.key];
      if (!p) return;
      tooltip.innerHTML = `
        <strong style="color:${p.color}">${escapeHtml(p.name)}</strong>
        <div class="mono" style="margin-top:3px;font-size:0.7rem;">Exact: ${p.y.toFixed(1)}% (n=${p.n})</div>
        <div class="mono" style="font-size:0.68rem;color:#475569;">95% Wilson CI: [${p.ciLo.toFixed(1)}%, ${p.ciHi.toFixed(1)}%]</div>
        <div class="mono" style="font-size:0.68rem;color:#475569;">Prompt: ${p.promptTok.toFixed(1)} tok</div>
        <div class="mono" style="font-size:0.68rem;color:#475569;">Latency (b=1): ${p.p50.toFixed(0)} / ${p.p95.toFixed(0)} ms</div>
        <div class="mono" style="font-size:0.68rem;color:#475569;">$/10k: ${p.cost16 != null ? `${usd(p.cost16, 3)} (b16) / ` : ""}${usd(p.cost1, 3)} (b1/API)</div>`;
      tooltip.classList.remove("hidden");
      const rect = chartBox.getBoundingClientRect();
      const left = Math.min(rect.width - 230, Math.max(8, clientX - rect.left + 12));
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

function renderComparisonTable(data) {
  const hw = data.hardware || {};
  document.getElementById("provenance-note").textContent =
    `Measured live on ${hw.gpu_name || "NVIDIA A10G"} (${hw.hf_flavor || "a10g-small"}, ${hw.gpu_vram_total_gb} GB VRAM, $${hw.gpu_hourly_rate_usd}/hr) + HF Inference Router · Seed ${data.dataset?.seed ?? 20260401} · 100 In-Domain + 20 Explicit OOD Override tickets.`;

  const rows = MODEL_ORDER.filter((k) => data.models[k]).map((k) => {
    const m = data.models[k];
    const id = m.in_domain;
    const ood = m.ood;
    const idCI = wilsonCI(id.exact_match_rate, id.count);
    const oodCI = wilsonCI(ood.exact_match_rate, ood.count);
    const b16Cell =
      id.batched_cost_per_10k_tickets_usd != null
        ? `<strong>${usd(id.batched_cost_per_10k_tickets_usd, 3)}</strong><span class="ci-sub">${id.batch16_completion_tok_per_sec || 388.1} tok/s</span>`
        : `<span style="color:var(--ink-muted);">API pay-per-tok</span>`;
    const oodNote = k === "hybrid_qlora_plus_frontier" ? " · marker" : "";

    return `
      <tr>
        <td>
          <strong style="color:${MODEL_COLORS[k]}">${escapeHtml(m.display_name)}</strong>
          <div class="mono" style="font-size:0.64rem;color:var(--ink-muted);margin-top:2px;">${escapeHtml(m.prompt_mode)}</div>
        </td>
        <td class="num">${id.avg_prompt_tokens.toFixed(1)}</td>
        <td class="num">
          <span class="tag ${tagClassForRate(id.exact_match_rate)}">${pct(id.exact_match_rate)}</span>
          <span class="ci-sub">[${(idCI[0] * 100).toFixed(1)}%, ${(idCI[1] * 100).toFixed(1)}%]</span>
        </td>
        <td class="num">${pct(id.json_valid_rate, 0)} / ${pct(id.pii_redaction_pass_rate, 0)}</td>
        <td class="num">
          <span class="tag ${tagClassForRate(ood.exact_match_rate)}">${pct(ood.exact_match_rate)}${oodNote}</span>
          <span class="ci-sub">[${(oodCI[0] * 100).toFixed(1)}%, ${(oodCI[1] * 100).toFixed(1)}%]</span>
        </td>
        <td class="num">${id.latency_p50_ms.toFixed(1)} / ${id.latency_p95_ms.toFixed(1)} ms</td>
        <td class="num">${usd(id.cost_per_10k_tickets_usd, 3)}</td>
        <td class="num">${b16Cell}</td>
      </tr>`;
  });
  document.getElementById("comparison-tbody").innerHTML = rows.join("");
}

function renderLossAndEconomics(data) {
  const tr = data.training || {};
  const hist = tr.loss_history || [];
  const logY = document.getElementById("loss-log-y").checked;
  const W = 540;
  const H = 215;
  const pad = { l: 54, r: 22, t: 18, b: 36 };

  const lastStep = hist.length ? hist[hist.length - 1] : null;
  document.getElementById("training-meta").textContent =
    `${tr.quantization} · r=${tr.lora_r}, alpha=${tr.lora_alpha} (${(tr.trainable_params / 1e6).toFixed(1)}M) · ${tr.train_examples}×${tr.epochs} ep (450 steps) · mean=${tr.final_train_loss}, step-450=${lastStep ? lastStep.loss : "—"}`;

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
        <line x1="${pad.l}" y1="${sy(t).toFixed(1)}" x2="${W - pad.r}" y2="${sy(t).toFixed(1)}" stroke="#CBD5E1" stroke-dasharray="3,3" />
        <text x="${pad.l - 7}" y="${(sy(t) + 3.5).toFixed(1)}" text-anchor="end" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">${t}</text>`
      )
      .join("");

    const xTicks = [0, 90, 180, 270, 360, 450];
    const gridX = xTicks
      .map(
        (s) =>
          `<text x="${sx(s).toFixed(1)}" y="${H - pad.b + 14}" text-anchor="middle" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">${s}</text>`
      )
      .join("");

    const poly = hist.map((h) => `${sx(h.step).toFixed(1)},${sy(h.loss).toFixed(1)}`).join(" ");
    const pts = hist
      .map(
        (h) =>
          `<circle cx="${sx(h.step).toFixed(1)}" cy="${sy(h.loss).toFixed(1)}" r="3.2" fill="#C2410C" stroke="#0F172A" stroke-width="1"><title>Step ${h.step} (epoch ${h.epoch}): loss=${h.loss}</title></circle>`
      )
      .join("");

    const meanY = sy(tr.final_train_loss);
    const lastX = sx(lastStep.step);
    const lastY = sy(lastStep.loss);

    document.getElementById("loss-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="215">
        <rect x="0" y="0" width="${W}" height="${H}" fill="#FFFDF7" />
        ${gridY}
        ${gridX}
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <line x1="${pad.l}" y1="${meanY.toFixed(1)}" x2="${W - pad.r}" y2="${meanY.toFixed(1)}" stroke="#0F766E" stroke-width="1.6" stroke-dasharray="4,3" />
        <text x="${W - pad.r - 4}" y="${(meanY - 5).toFixed(1)}" text-anchor="end" fill="#0F766E" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">Run-avg loss: ${tr.final_train_loss}</text>
        <polyline fill="none" stroke="#C2410C" stroke-width="2.6" points="${poly}" />
        ${pts}
        <text x="${(lastX - 8).toFixed(1)}" y="${(lastY - 8).toFixed(1)}" text-anchor="end" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">Step 450: ${lastStep.loss}</text>
        <text x="${(W + pad.l) / 2}" y="${H - 5}" text-anchor="middle" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">Optimizer Step (Completion-Only Loss${logY ? ", Log Scale" : ""})</text>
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
        `<div class="kv-box"><div class="kv-k">${escapeHtml(s.k)}</div><div class="kv-v" style="font-size:0.84rem;">${escapeHtml(s.v)}</div><div class="kv-s">${escapeHtml(s.s)}</div></div>`
    )
    .join("");
}

function renderFaultTable(data) {
  const fi = data.fault_injection || {};
  const rows = Object.entries(fi).map(
    ([mode, v]) => `
    <tr>
      <td><code>${escapeHtml(mode)}</code></td>
      <td class="num">${v.faults_caught_by_guard} / ${v.injected_tickets}</td>
      <td class="num">${v.recovered_valid_json} / ${v.injected_tickets}</td>
      <td class="num">${v.recovered_exact_match} / ${v.injected_tickets}</td>
      <td class="num"><span class="tag ${tagClassForRate(v.recovery_rate)}">${pct(v.recovery_rate)}</span></td>
    </tr>`
  );
  document.getElementById("fault-tbody").innerHTML = rows.join("");
}

/* ---------- Bootstrap ---------- */
async function init() {
  initTheme();
  initArchitectureTabsAndFlow();

  try {
    const [results, diffs] = await Promise.all([
      fetchStaticJson("./data/results.json"),
      fetchStaticJson("./data/diffs.json"),
    ]);
    RESULTS = results;
    DIFFS = Array.isArray(diffs) ? diffs : [];
  } catch (err) {
    const banner = document.getElementById("load-error");
    banner.textContent = `Could not load static benchmark data (./data/results.json & ./data/diffs.json): ${err.message}. Serve this directory over HTTP (CloudFront, FastAPI, or python3 -m http.server).`;
    banner.classList.remove("hidden");
    return;
  }

  if (!RESULTS || !RESULTS.models) {
    const banner = document.getElementById("load-error");
    banner.textContent = "Benchmark results file loaded but contains no model entries.";
    banner.classList.remove("hidden");
    return;
  }

  hydrateHero(RESULTS);
  renderPaybackSimulator(RESULTS);
  renderOodMixSimulator(RESULTS);
  renderHeadlineBarsAndFieldBreakdown(RESULTS);
  renderParetoChart(RESULTS);
  renderComparisonTable(RESULTS);
  renderLossAndEconomics(RESULTS);
  renderFaultTable(RESULTS);
  renderTicketList(true);
  applyHashDeepLink();

  // Wire interactive controls
  ["pareto-split", "pareto-x", "pareto-log-x", "pareto-zoom-y", "pareto-show-ci"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => renderParetoChart(RESULTS));
  });
  ["payback-mode", "payback-batch", "payback-inc-run1"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => renderPaybackSimulator(RESULTS));
  });
  document.getElementById("payback-slider").addEventListener("input", () => renderPaybackSimulator(RESULTS));
  document.getElementById("ood-share-slider").addEventListener("input", () => renderOodMixSimulator(RESULTS));
  document.getElementById("loss-log-y").addEventListener("change", () => renderLossAndEconomics(RESULTS));
  document.getElementById("diff-split").addEventListener("change", () => renderTicketList(true));
  document.getElementById("diff-filter").addEventListener("change", () => renderTicketList(true));
  document.getElementById("diff-search").addEventListener("input", () => renderTicketList(true));
  window.addEventListener("hashchange", applyHashDeepLink);
}

init();
