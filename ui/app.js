/* Dashboard controller for the QLoRA 1.5B vs. Frontier benchmark page.
 * Loads benchmark summaries from ./data/results.json and per-ticket records from ./data/diffs.json.
 */

"use strict";

const MODEL_ORDER = [
  "base_qwen25_1.5b",
  "qlora_qwen25_1.5b",
  "frontier_llama33_70b",
  "frontier_qwen25_72b",
  "hybrid_qlora_plus_frontier",
];

// High-contrast ink colors for charts and tables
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

// Recorded Run 1 A10G job cost (6b18f4856c85904311536b09, 468.5 s at $1.00/hr)
const RUN1_TRAIN_COST_USD = 0.1301;

let RESULTS = null;
let DIFFS = [];
let SELECTED_TICKET_ID = null;
let CURRENT_ZOOM = 1.0;

// Interactive routing diagram state
const FLOW_STATE = {
  scenario: "id_fast",
  playing: true,
  progress: 0,
  stepIdx: 0,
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
function populateHero(data) {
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
      `${hw.gpu_name || "NVIDIA A10G"} (${hw.hf_flavor || "a10g-small"}, $${Number(hw.gpu_hourly_rate_usd || 1).toFixed(2)}/hr) · $${Number(tr.training_cost_usd).toFixed(4)} Train Cost`;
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
    `Matches Qwen-72B (${pct(q72.in_domain.exact_match_rate, 0)}, p=1.00); ${pct(qlora.in_domain.exact_match_rate, 0)} vs Llama-70B (${pct(l70.in_domain.exact_match_rate, 0)}, p=0.405 n.s.) · CI [${(qIdCI[0] * 100).toFixed(1)}%, ${(qIdCI[1] * 100).toFixed(1)}%]`;

  document.getElementById("kpi-cost").textContent = `${costRatio72}×–${costRatio70}×`;
  document.getElementById("kpi-cost-sub").textContent =
    `${usd(qlora.in_domain.batched_cost_per_10k_tickets_usd, 3)} (b=16) to ${usd(qlora.in_domain.cost_per_10k_tickets_usd, 3)} (b=1) vs ${usd(q72.in_domain.cost_per_10k_tickets_usd, 3)} (72B) / ${usd(l70.in_domain.cost_per_10k_tickets_usd, 3)} (70B)`;

  const promptCutFactor =
    econ.prompt_token_reduction_factor ??
    (q72.in_domain.avg_prompt_tokens / Math.max(qlora.in_domain.avg_prompt_tokens, 1)).toFixed(1);
  document.getElementById("kpi-prompt").textContent = `${promptCutFactor}× Smaller`;
  document.getElementById("kpi-prompt-sub").textContent =
    `${qlora.in_domain.avg_prompt_tokens.toFixed(0)} vs ${q72.in_domain.avg_prompt_tokens.toFixed(0)} avg prompt tokens · $${Number(tr.training_cost_usd).toFixed(4)} A10G train (${hw.qlora_train_peak_vram_gb} GB VRAM)`;

  document.getElementById("kpi-ood").textContent =
    `${(qlora.ood.exact_match_rate * 100).toFixed(0)}% → ${(hyb.ood.exact_match_rate * 100).toFixed(0)}%`;
  document.getElementById("kpi-ood-sub").textContent =
    `QLoRA alone drops to ${(qlora.ood.exact_match_rate * 100).toFixed(0)}%; explicit addendum marker routes to 72B by construction`;
}

/* ---------- §02 Interactive Hybrid Flow, Training Visual & Under-the-Hood Walkthrough ---------- */
const FLOW_SCENARIOS = {
  id_fast: {
    mode: "svg",
    title: "In-Domain Ticket → QLoRA 1.5B Fast Path",
    color: "#059669",
    tagClass: "tag-pass",
    tagLabel: "FAST PATH · 100 / 120 TICKETS",
    activePath: "path-id-fast",
    // Normalized path offsets aligned to Node 01/02 -> Node 03 -> Node 04 -> Output
    stepAnchors: [0.09, 0.42, 0.72, 0.96],
    stepBounds: [0.24, 0.58, 0.85, 1.01],
    ticketBadge: "TST-0031 · POL-VIP-10 · APAC / starter (VIP) · 267 tok (274 avg)",
    steps: [
      "01–02. Ticket enters the Addendum Gate (is_ood_ticket): no [RUNTIME POLICY ADDENDUM] field or header is present.",
      "03. Compact zero-shot prompt (274.0 avg tokens—6.6× shorter than 72B's 1,809 tokens) runs on the merged bf16 Qwen2.5-1.5B model.",
      "04. RoutingValidator checks fence-free JSON, closed Pydantic enums, and regex PII redaction before emitting the routing decision.",
      "Output. Emitted at $0.562/10k (batch=16 saturated) or $5.563/10k (batch=1), hitting 100% queue and policy_code accuracy (88.0% full exact).",
    ],
    metrics: [
      { k: "Prompt Tokens", v: "274.0 (6.6× cut)" },
      { k: "Cost / 10k (b=16)", v: "$0.562" },
      { k: "In-Domain Exact", v: "88.0% (100% queue)" },
      { k: "Routed on Fast Path", v: "100 / 100 ID" },
    ],
    takeaway:
      "On TST-0031 (APAC/starter, VIP account, category=change), QLoRA applies VIP Rule 7 (enterprise-tam / POL-VIP-10), while prompted Qwen2.5-72B misroutes to infra-sre (POL-CHANGE-08).",
    underHood: {
      kicker: "How It Works Under the Hood · Policy-in-Weights Prompt Compression",
      title: "Why fine-tuning cuts 1,809 prompt tokens down to 274 tokens",
      visualHtml: `
        <div class="prompt-compare-stack">
          <div>
            <div class="prompt-bar-label">
              <span>Prompted 70B / 72B Frontier (Full Policy + 3-Shot)</span>
              <span>1,809 avg tokens / call</span>
            </div>
            <div class="prompt-bar">
              <div class="prompt-seg" style="width:49%;background:#0F766E;" title="12 Static Policy Rules (~890 tok)">12 Policy Rules (~890)</div>
              <div class="prompt-seg" style="width:36%;background:#64748B;" title="3 Few-Shot Examples (~645 tok)">3-Shot Examples (~645)</div>
              <div class="prompt-seg" style="width:15%;background:#C2410C;" title="Schema + Ticket (~274 tok)">Ticket</div>
            </div>
          </div>
          <div>
            <div class="prompt-bar-label">
              <span>Fine-Tuned QLoRA 1.5B (Compact Zero-Shot)</span>
              <span>274 avg tokens / call (6.6× smaller)</span>
            </div>
            <div class="prompt-bar">
              <div class="prompt-seg" style="width:15.1%;background:#059669;" title="Compact Schema + Ticket (274 tok)">274 tok</div>
              <div class="prompt-seg" style="width:84.9%;background:var(--bg-subtle);color:var(--ink-muted);">1,535 static rule &amp; example tokens encoded in merged weights ΔW</div>
            </div>
          </div>
        </div>`,
      paragraphs: [
        "<strong>Context window vs. weights:</strong> A prompted frontier model has no persistent memory of your company's 12 SLA rules, so every API request must re-send ~1,535 tokens of static policy text and few-shot examples in the prompt. Fine-tuning folds that static precedence tree into 36.9M low-rank weight updates (<code>ΔW = (α/r)·B·A</code> across all 7 attention and MLP projections), leaving only the compact schema instruction and per-ticket fields (274 tokens) in the prompt.",
        "<strong>Zero-overhead serving via merge:</strong> After training in 4-bit NF4, <code>merge_and_unload()</code> folds the trained LoRA matrices directly back into the standard <code>bfloat16</code> Qwen2.5-1.5B base weights. At serving time it runs as a plain 1.5B model with zero adapter dispatch overhead (4.16 GB peak VRAM).",
        "<strong>Commercial trade-off (prompt caching):</strong> Because the ~1,535-token static policy prefix (out of 1,809 total prompt tokens) is identical across tickets, provider prompt caching can discount repeated input tokens significantly—making prefix caching the main commercial factor to weigh against the 12.2× uncached cost ratio.",
      ],
      codeFile: "scripts/train_and_eval_qlora.py (condensed, lines 510–539 & 629–630)",
      code: `bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
lora_config = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
# After training: fold LoRA ΔW into bf16 base weights for plain 1.5B serving
ft_model = PeftModel.from_pretrained(merged_base, adapter_dir)
ft_model = ft_model.merge_and_unload()`,
    },
  },

  ood_escape: {
    mode: "svg",
    title: "Out-of-Distribution Addendum → 72B Escape Hatch",
    color: "#C2410C",
    tagClass: "tag-accent",
    tagLabel: "ESCAPE HATCH · 20 / 120 TICKETS",
    activePath: "path-ood-escape",
    stepAnchors: [0.09, 0.32, 0.64, 0.96],
    stepBounds: [0.22, 0.48, 0.84, 1.01],
    ticketBadge: "OOD-0014 · [RUNTIME POLICY ADDENDUM]: POL-DR-TEST-16 · 1,903 tok (1,885 avg)",
    steps: [
      "01. Ticket arrives with an inline [RUNTIME POLICY ADDENDUM] specifying unseen queue chaos-ops, SEV4, and a 72-hour SLA.",
      "02. Addendum Gate (is_ood_ticket) detects the structured runtime_addendum field (or header) and bypasses QLoRA (standalone QLoRA drops to 55.0% on OOD addenda).",
      "05. Request routes to prompted Qwen2.5-72B (1,885.5 avg tokens, $7.135/10k, 4.5s p50 / 6.5s p95), which follows the inline override at 100.0%.",
      "Output. Clears RoutingValidator at 100% OOD exact match by construction on explicit addenda; unlabeled policy drift still needs entropy or canary gates.",
    ],
    metrics: [
      { k: "QLoRA Standalone", v: "55.0% (9/20 miss)" },
      { k: "Hybrid (Marker Gate)", v: "100.0% (20/20)" },
      { k: "72B OOD $/10k", v: "$7.135 (4.5s p50)" },
      { k: "OOD Structure", v: "5 addenda × 4 tix" },
    ],
    takeaway:
      "Escaped tickets inherit Qwen2.5-72B latency (4,511 ms p50 / 6,467 ms p95 on OOD), so hybrid system latency is bimodal: fast on routine tickets, frontier-paced on overrides.",
    underHood: {
      kicker: "How It Works Under the Hood · Why Fine-Tuned Priors Snap Back on OOD Addenda",
      title: "Why untuned Base 1.5B scores 100% on OOD while fine-tuned QLoRA 1.5B drops to 55%",
      visualHtml: `
        <div class="ood-case-box">
          <div class="mono" style="font-weight:700;color:var(--fail);margin-bottom:0.35rem;">Concrete Failure 1 — OOD-0014 (Complete Policy Reversion)</div>
          <div class="mono" style="margin-bottom:0.35rem;"><strong>Inline Addendum:</strong> "Temporary Policy POL-DR-TEST-16: Any outage ticket tagged [DR-DRILL] ... MUST override infra-sre to queue='chaos-ops', severity='SEV4', sla_hours=72, requires_escalation=false, policy_code='POL-DR-TEST-16'."</div>
          <div class="mono" style="color:var(--pass);"><strong>Expected &amp; 72B / Base 1.5B:</strong> queue="chaos-ops", severity="SEV4", sla_hours=72, policy_code="POL-DR-TEST-16"</div>
          <div class="mono" style="color:var(--fail);"><strong>Standalone QLoRA 1.5B:</strong> queue="infra-sre", severity="SEV1", sla_hours=1, policy_code="POL-OUTAGE-04"</div>
        </div>
        <div class="ood-case-box" style="border-left-color:var(--amber);margin-top:0.55rem;">
          <div class="mono" style="font-weight:700;color:var(--amber-dark);margin-bottom:0.35rem;">Concrete Failure 2 — OOD-0009 (SLA-Value Snapping: 8h → 4h)</div>
          <div class="mono" style="color:var(--pass);"><strong>Expected (POL-AI-AUDIT-15):</strong> queue="ai-governance", severity="SEV2", <u>sla_hours=8</u></div>
          <div class="mono" style="color:var(--fail);"><strong>Standalone QLoRA 1.5B:</strong> queue="ai-governance", severity="SEV2", <u>sla_hours=4</u> (consistent with the in-domain SEV2 → 4h prior)</div>
        </div>`,
      paragraphs: [
        "<strong>Why untuned Base 1.5B hits 100% on OOD (but only 43% in-domain):</strong> Each OOD addendum explicitly spells out the exact target fields inside the ticket text. Because the untuned base model still follows inline instructions verbatim, it copies the override fields accurately—showing that QLoRA's 55% score is a <em>fine-tuning rigidity effect</em>, not a 1.5B capacity limit.",
        "<strong>Likely mechanism &amp; addendum clustering:</strong> Across all 600 training tickets, the target JSON depended only on structured metadata with zero inline override examples. Errors cluster strongly by addendum rather than firing uniformly: <code>POL-AI-AUDIT-15</code> (4/4 misses, all 8h → 4h), <code>POL-PARTNER-17</code> (3/4 misses: one 6h → 4h snap + two full reversions), and <code>POL-DR-TEST-16</code> (2/4 full reversions), whereas <code>POL-SANCTIONS-13</code> (0/4) and <code>POL-HOLIDAY-14</code> (0/4, including unseen SEV3/48h) pass cleanly.",
        "<strong>Alternative mitigation:</strong> Instead of (or alongside) a marker gate, you can mix synthetic override examples into fine-tuning data so the model learns to attend to inline addenda. That trades some static compression simplicity for in-context flexibility and was not tested here.",
      ],
      codeFile: "src/qlora_bench/validator.py & hybrid_router.py (condensed)",
      code: `def is_ood_ticket(ticket: TicketInput) -> bool:
    if ticket.runtime_addendum and ticket.runtime_addendum.strip():
        return True
    return "[RUNTIME POLICY ADDENDUM]" in f"{ticket.subject} {ticket.body}"

# Inside HybridTicketRouter.route(ticket):
if is_ood_ticket(ticket):
    f_call = self.frontier_client.generate(ticket)
    return self._finalize_frontier(
        ticket=ticket, f_call=f_call, reason="ood_runtime_addendum",
        status_on_ok="routed_frontier_ood", ...
    )`,
    },
  },

  loss_upgrade: {
    mode: "training",
    title: "Training Mechanics: 4-bit NF4 QLoRA & Completion-Only (-100) Masking",
    color: "#6D28D9",
    tagClass: "tag-violet",
    tagLabel: "TRAINING · RUN 1 vs RUN 2",
    activePath: null,
    stepAnchors: [0, 0, 0, 0],
    stepBounds: [1, 1, 1, 1],
    ticketBadge: "NVIDIA A10G · 600 train × 6 epochs ÷ bs 8 = 450 steps · $0.2062",
    steps: [
      "1. Quantize & Freeze: Base Qwen2.5-1.5B weights load in 4-bit NormalFloat (NF4) double-quantization (~5.16 GB peak VRAM); only 36.9M LoRA parameters train in bfloat16.",
      "2. Mask Prompt Tokens (-100): Prompt text is 77.7% of each sequence (274 / 352.5 tokens). Setting prompt labels to -100 focuses cross-entropy loss solely on the 78.5-token JSON completion.",
      "3. Merge to bf16: After training, merge_and_unload() folds ΔW = (α/r)·BA into bfloat16 base weights so inference runs with zero adapter latency.",
      "4. Six hyperparameters changed between Run 1 (22.0%) and Run 2 (88.0%), so the +66 pp jump cannot be attributed to masking alone.",
    ],
    metrics: [
      { k: "Run 1 → Run 2 Exact", v: "22.0% → 88.0%" },
      { k: "Prompt Share Masked", v: "77.7% (-100)" },
      { k: "Avg / Step-450 Loss", v: "0.0570 / 0.0063" },
      { k: "A10G Train Cost", v: "$0.2062 (742.3s)" },
    ],
    takeaway:
      "Both Run 1 and Run 2 evaluated on the compact 274-token prompt (without the 1,809-token rulebook), so Run 1's 22.0% falling below Base 1.5B's 43.0% is consistent with the adapter not yet having absorbed rules it could no longer read in-context; the six-variable confound means the cause is not isolated.",
    underHood: {
      kicker: "How It Works Under the Hood · NF4 Quantization, Loss Masking & Merge",
      title: "What changed between Run 1 (22.0%) and Run 2 (88.0%)",
      visualHtml: "",
      paragraphs: [
        "<strong>4-bit NF4 + LoRA:</strong> NormalFloat 4-bit (<code>nf4</code>) uses an information-theoretically optimal 4-bit grid for normally distributed transformer weights, plus double quantization of the scaling constants. Freezing the quantized base and training low-rank adapters (<code>r=32, alpha=64</code>, 36.9M trainable weights) across all 7 linear projections (<code>q/k/v/o/gate/up/down_proj</code>) keeps A10G training memory at <strong>5.16 GB</strong>.",
        "<strong>Why completion-only masking matters conceptually:</strong> In PyTorch cross-entropy, tokens with <code>label = -100</code> contribute zero gradient. In Run 1 (unmasked), 274 of every 352.5 sequence tokens belonged to the fixed compact system prompt, ticket metadata, and ticket prose rather than the 78.5-token target JSON. Masking the prompt aligns the training objective exclusively with the structured JSON output the model must generate at inference.",
        "<strong>Merge caveat &amp; confounded upgrade:</strong> Folding a 4-bit-trained adapter into unquantized <code>bfloat16</code> weights can introduce quantization-mismatch drift (not isolated separately here), though in-domain accuracy still reached 88.0%. Because Run 2 simultaneously changed six hyperparameters—(1) prompt masking, (2) LoRA rank <code>16→32</code>, (3) <code>alpha 32→64</code>, (4) epochs <code>3→6</code>, (5) effective batch size <code>16→8</code> (yielding 450 steps), and (6) learning rate <code>2e-4→3e-4</code>—isolating masking alone requires one ~$0.21 control run.",
      ],
      codeFile: "scripts/train_and_eval_qlora.py (condensed, lines 414–438)",
      code: `def build_completion_only_dataset(train_data, tokenizer) -> Dataset:
    eos_suffix = tokenizer.eos_token or "<|im_end|>"
    rows = []
    for ex in train_data:
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "system", "content": COMPACT_SYSTEM_PROMPT},
             {"role": "user", "content": ex["prompt_text"]}],
            tokenize=False, add_generation_prompt=True,
        )
        completion_str = json.dumps(ex["ground_truth"], ensure_ascii=False) + eos_suffix
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        comp_ids = tokenizer(completion_str, add_special_tokens=False)["input_ids"]
        rows.append({
            "input_ids": prompt_ids + comp_ids,
            "attention_mask": [1] * (len(prompt_ids) + len(comp_ids)),
            "labels": [-100] * len(prompt_ids) + comp_ids,  # Mask 77.7% prompt
        })
    return Dataset.from_list(rows)`,
    },
  },

  fault_guard: {
    mode: "svg",
    title: "Fault Guardrail Recovery (Malformed JSON / PII Leak → 72B)",
    color: "#DC2626",
    tagClass: "tag-fail",
    tagLabel: "FAULT GUARDRAIL · 50 / 50 CAUGHT",
    activePath: "path-fault-fallback",
    stepAnchors: [0.09, 0.34, 0.56, 0.94],
    stepBounds: [0.22, 0.46, 0.72, 1.01],
    ticketBadge: "Fault Injection · 5 Modes × Same 10 In-Domain Tickets · 100% Valid-JSON Recovery",
    steps: [
      "01–03. Clean in-domain ticket runs through QLoRA 1.5B, where one of 5 faults is injected (malformed_json, markdown_fence, pii_leak, timeout, or invalid_enum).",
      "04. HybridTicketRouter catches timeouts via its client-error branch (10/10), while RoutingValidator rejects the other 4 fault modes (40/40) via strict JSON, Pydantic enums, and regex PII checks.",
      "05. Rejection triggers the fallback arc to Qwen2.5-72B—recovering 10/10 valid JSON outputs in every mode (8/10 exact match on those 10 tickets).",
      "Output. On uncorrupted in-domain traffic, routed_frontier_fallback = 0 because all 12 QLoRA misses were schema-valid JSON (5 spurious billing escalations, 4 IAM and 3 outage tier errors).",
    ],
    metrics: [
      { k: "Injected Faults Caught", v: "50 / 50 (5 modes)" },
      { k: "Valid-JSON Recovery", v: "100.0% (10/10)" },
      { k: "72B Exact Match", v: "80.0% (8/10)" },
      { k: "Clean ID Fallbacks", v: "0 / 100 ID" },
    ],
    takeaway:
      "Client-error checks and deterministic validators catch timeouts, syntax, enum, and pattern-matched PII errors reliably, but cannot detect valid JSON with wrong policy semantics (such as spurious billing escalations).",
    underHood: {
      kicker: "How It Works Under the Hood · Deterministic Guardrail & Fallback Boundary",
      title: "What HybridTicketRouter and RoutingValidator catch—and what silently slips through",
      visualHtml: "",
      paragraphs: [
        "<strong>Client-error check + three validator gates:</strong> Adapter timeouts are caught immediately in <code>HybridTicketRouter.route()</code> via <code>if q_call.error:</code> before parsing runs. Otherwise, <code>RoutingValidator.validate()</code> runs three sequential checks: (1) strict fence-free <code>json.loads()</code>, (2) raw PII scanning combining regex patterns (email, IPv4, <code>ACCT-*</code>, phone) with exact input PII token matching, and (3) closed Pydantic enum validation (<code>RoutingDecision</code> for in-domain, <code>OODRoutingDecision</code> for addenda).",
        "<strong>Why 0 fallbacks fired on clean in-domain tickets:</strong> QLoRA achieved 100% valid JSON and 100% PII redaction pass rate across all 100 clean test tickets. Its 12 misses were schema-valid JSON objects: 5 spurious <code>requires_escalation=true</code> flags on non-VIP <code>POL-BILLING-07</code> tickets ($950–$14.5k), 4 <code>POL-IAM-05</code> tier errors, and 3 <code>POL-OUTAGE-04</code> tier errors—all of which satisfy every schema and regex rule.",
        "<strong>Scope boundary:</strong> Pattern-based PII scanning caught 10/10 injected leaks in the fault test, but regex matching is not a formal guarantee against novel or unstructured sensitive strings (such as personal names or free-form secrets).",
      ],
      codeFile: "src/qlora_bench/validator.py (condensed, lines 29–55)",
      code: `def validate(self, raw_output: str, ticket: TicketInput) -> ValidationResult:
    parsed, parse_err = parse_strict_json(raw_output)
    if parsed is None:
        return ValidationResult(ok=False, error_code=parse_err.split(":")[0])

    known_pii = extract_pii_tokens(f"{ticket.subject} {ticket.body}")
    if contains_raw_pii(raw_output, known_pii):
        return ValidationResult(ok=False, error_code="pii_leak_detected")

    schema_cls = OODRoutingDecision if ticket.runtime_addendum else RoutingDecision
    try:
        validated = schema_cls.model_validate(parsed)
    except ValidationError:
        return ValidationResult(ok=False, error_code="schema_validation_error")

    return ValidationResult(ok=True, decision=validated.model_dump())`,
    },
  },
};

function buildRoutingFlowSvg() {
  return `
  <svg id="routing-flow-svg" viewBox="0 0 940 360" role="img" aria-label="Hybrid ticket router diagram">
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

    <rect x="0" y="0" width="940" height="360" fill="#FFFDF7" />
    <rect x="0" y="0" width="940" height="360" fill="url(#paper-dots)" />

    <!-- Scenario Ticket Banner -->
    <rect x="21" y="13" width="660" height="24" fill="#0F172A" />
    <rect x="18" y="10" width="660" height="24" fill="#FFEDD5" stroke="#0F172A" stroke-width="1.8" />
    <text id="svg-ticket-label" x="28" y="26" fill="#0F172A" font-size="10.2" font-family="Martian Mono, monospace" font-weight="700">TST-0031 · POL-VIP-10 · APAC / starter (VIP) · 267 tok (274 avg)</text>

    <!-- Connector Paths -->
    <path id="path-id-fast" d="M 152 182 L 222 182 C 262 182, 286 98, 344 98 L 580 98 L 748 98 C 778 98, 782 182, 804 182"
          fill="none" stroke="#059669" stroke-width="2.6" stroke-opacity="0.35" marker-end="url(#arr-pass)" />

    <path id="path-ood-escape" d="M 152 182 L 222 182 C 262 182, 286 270, 344 270 L 748 270 C 778 270, 782 182, 804 182"
          fill="none" stroke="#C2410C" stroke-width="2.6" stroke-opacity="0.35" marker-end="url(#arr-accent)" />

    <path id="path-fault-fallback" d="M 152 182 L 222 182 C 262 182, 286 98, 344 98 L 664 98 C 674 162, 608 188, 548 210 C 508 225, 506 250, 530 270 L 748 270 C 778 270, 782 182, 804 182"
          fill="none" stroke="#DC2626" stroke-width="2.4" stroke-dasharray="6,4" stroke-opacity="0.35" marker-end="url(#arr-fail)" />

    <!-- Path Labels -->
    <text x="346" y="45" fill="#059669" font-size="10.2" font-family="Martian Mono, monospace" font-weight="700">IN-DOMAIN (100/120) · 274 TOK · $0.562/10K (b=16)</text>
    <text x="346" y="335" fill="#C2410C" font-size="10.2" font-family="Martian Mono, monospace" font-weight="700">[RUNTIME POLICY ADDENDUM] (20/120) · 1,885 TOK · $7.135/10K</text>
    <text x="634" y="190" fill="#DC2626" font-size="10" font-family="Martian Mono, monospace" font-weight="700">GUARD REJECT → 72B</text>

    <!-- Node 01: Incoming Ticket -->
    <g id="node-ticket">
      <rect x="21" y="141" width="132" height="86" fill="#0F172A" />
      <rect x="18" y="138" width="132" height="86" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="18" y="138" width="132" height="6" fill="#0F766E" />
      <text x="84" y="160" text-anchor="middle" fill="#0F766E" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">01 · TICKET</text>
      <text x="84" y="180" text-anchor="middle" fill="#0F172A" font-size="12" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Metadata + Prose</text>
      <text x="84" y="198" text-anchor="middle" fill="#475569" font-size="9.6" font-family="Martian Mono, monospace">Raw PII inside</text>
      <text x="84" y="214" text-anchor="middle" fill="#475569" font-size="9.2" font-family="Martian Mono, monospace">120 eval tickets</text>
    </g>

    <!-- Node 02: Addendum Gate -->
    <g id="node-gate">
      <rect x="193" y="141" width="122" height="86" fill="#0F172A" />
      <rect x="190" y="138" width="122" height="86" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="190" y="138" width="122" height="6" fill="#6D28D9" />
      <text x="251" y="160" text-anchor="middle" fill="#6D28D9" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">02 · GATE</text>
      <text x="251" y="180" text-anchor="middle" fill="#0F172A" font-size="11.5" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Addendum Check</text>
      <text x="251" y="198" text-anchor="middle" fill="#475569" font-size="9.4" font-family="Martian Mono, monospace">is_ood_ticket()</text>
      <text x="251" y="214" text-anchor="middle" fill="#475569" font-size="9.2" font-family="Martian Mono, monospace">Field + marker</text>
    </g>

    <!-- Node 03: QLoRA 1.5B Fast Path -->
    <g id="node-qlora">
      <rect x="347" y="57" width="204" height="94" fill="#0F172A" />
      <rect x="344" y="54" width="204" height="94" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="344" y="54" width="204" height="6" fill="#059669" />
      <text x="446" y="75" text-anchor="middle" fill="#059669" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">03 · QLORA 1.5B FAST PATH</text>
      <text x="446" y="95" text-anchor="middle" fill="#0F172A" font-size="12.5" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Merged Qwen2.5-1.5B (bf16)</text>
      <text x="446" y="114" text-anchor="middle" fill="#475569" font-size="9.6" font-family="Martian Mono, monospace">r=32 · 36.9M · ID 88%</text>
      <text x="446" y="132" text-anchor="middle" fill="#059669" font-size="9.6" font-family="Martian Mono, monospace" font-weight="700">Queue 100% · OOD 55%</text>
    </g>

    <!-- Node 04: Schema & PII Guard -->
    <g id="node-validator">
      <rect x="587" y="57" width="160" height="94" fill="#0F172A" />
      <rect x="584" y="54" width="160" height="94" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="584" y="54" width="160" height="6" fill="#0F766E" />
      <text x="664" y="75" text-anchor="middle" fill="#0F766E" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">04 · SCHEMA/PII GUARD</text>
      <text x="664" y="95" text-anchor="middle" fill="#0F172A" font-size="12" font-family="Schibsted Grotesk, sans-serif" font-weight="800">RoutingValidator</text>
      <text x="664" y="114" text-anchor="middle" fill="#475569" font-size="9.6" font-family="Martian Mono, monospace">Strict JSON + Enums</text>
      <text x="664" y="132" text-anchor="middle" fill="#475569" font-size="9.6" font-family="Martian Mono, monospace">Regex PII Check</text>
    </g>

    <!-- Node 05: Frontier Escape Hatch -->
    <g id="node-frontier">
      <rect x="377" y="223" width="320" height="92" fill="#0F172A" />
      <rect x="374" y="220" width="320" height="92" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="374" y="220" width="320" height="6" fill="#C2410C" />
      <text x="534" y="242" text-anchor="middle" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">05 · 72B ESCAPE HATCH / FALLBACK</text>
      <text x="534" y="262" text-anchor="middle" fill="#0F172A" font-size="12.5" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Prompted Qwen2.5-72B (3-Shot Policy)</text>
      <text x="534" y="281" text-anchor="middle" fill="#475569" font-size="9.6" font-family="Martian Mono, monospace">ID: 88.0% · OOD Override: 100.0% (20/20)</text>
      <text x="534" y="299" text-anchor="middle" fill="#C2410C" font-size="9.6" font-family="Martian Mono, monospace" font-weight="700">$6.854/10k (ID) · $7.135/10k (OOD · 4.5s p50)</text>
    </g>

    <!-- Output -->
    <g id="node-output">
      <rect x="807" y="137" width="116" height="94" fill="#0F172A" />
      <rect x="804" y="134" width="116" height="94" fill="#FFFFFF" stroke="#0F172A" stroke-width="2" />
      <rect x="804" y="134" width="116" height="6" fill="#0F172A" />
      <text x="862" y="156" text-anchor="middle" fill="#0F172A" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">OUTPUT</text>
      <text x="862" y="176" text-anchor="middle" fill="#0F172A" font-size="12" font-family="Schibsted Grotesk, sans-serif" font-weight="800">Strict JSON</text>
      <text x="862" y="195" text-anchor="middle" fill="#059669" font-size="8.8" font-family="Martian Mono, monospace" font-weight="700">0 Raw PII (Bench)</text>
      <text x="862" y="213" text-anchor="middle" fill="#C2410C" font-size="9.4" font-family="Martian Mono, monospace" font-weight="700">88% ID · 100% OOD</text>
    </g>

    <!-- Animated Packet -->
    <g id="flow-packet" filter="url(#packet-glow)">
      <circle id="packet-halo" cx="152" cy="182" r="12" fill="#059669" opacity="0.32" />
      <circle id="packet-core" cx="152" cy="182" r="6.5" fill="#059669" stroke="#0F172A" stroke-width="2" />
    </g>
  </svg>`;
}

function buildTrainingMechanicsVisual() {
  return `
  <div class="training-diagram-wrap">
    <!-- 1. Completion-Only Loss Masking Token Strip -->
    <div class="mask-strip-box">
      <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:0.4rem;">
        <span class="mono" style="font-size:0.72rem;font-weight:700;color:var(--ink);">COMPLETION-ONLY LOSS MASKING (AVERAGE SEQUENCE: 352.5 TOKENS)</span>
        <span class="tag tag-violet">PyTorch ignore_index = -100</span>
      </div>
      <div class="mask-bar">
        <div class="mask-seg-ignored" style="width:77.7%;" title="274.0 prompt tokens masked with labels=-100">
          PROMPT TOKENS: 274.0 tok (77.7%) · labels = -100 (zero gradient)
        </div>
        <div class="mask-seg-active" style="width:22.3%;" title="78.5 JSON completion tokens supervised">
          JSON: 78.5 tok (22.3%) · ACTIVE LOSS
        </div>
      </div>
      <div class="mono" style="font-size:0.66rem;color:var(--ink-muted);">
        4-bit NF4 frozen base weights + bf16 LoRA adapters (<code>r=32, alpha=64</code>, 36.9M params across 7 projections) → <code>merge_and_unload()</code> into plain bf16 weights for serving.
      </div>
    </div>

    <!-- 2. Run 1 vs. Run 2 Config Comparison Table -->
    <div class="table-wrap" style="box-shadow:none;">
      <table>
        <thead>
          <tr>
            <th>Run (Both on Compact 274-Tok Prompt)</th>
            <th>Loss Scope</th>
            <th>LoRA Config</th>
            <th>Schedule (Epochs / Steps / Batch / LR)</th>
            <th class="num">Peak VRAM</th>
            <th class="num">Train Cost</th>
            <th class="num">In-Domain Exact</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Run 1</strong> <span class="mono" style="color:var(--ink-muted);font-size:0.65rem;">(6b18f485)</span></td>
            <td>Full sequence (unmasked)</td>
            <td class="mono">r=16, α=32</td>
            <td class="mono">3 ep · 114 steps · bs=16 · 2e-4</td>
            <td class="num">3.53 GB</td>
            <td class="num">$0.1301</td>
            <td class="num"><span class="tag tag-fail">22.0%</span></td>
          </tr>
          <tr>
            <td><strong style="color:var(--pass);">Run 2 (Shipped)</strong> <span class="mono" style="color:var(--ink-muted);font-size:0.65rem;">(6b18f935)</span></td>
            <td><strong>Completion-only (<code>-100</code>)</strong></td>
            <td class="mono"><strong>r=32, α=64</strong></td>
            <td class="mono"><strong>6 ep · 450 steps · bs=8 · 3e-4</strong></td>
            <td class="num"><strong>5.16 GB</strong></td>
            <td class="num"><strong>$0.2062</strong></td>
            <td class="num"><span class="tag tag-pass">88.0%</span></td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>`;
}

function renderFlowCaption(scenarioKey, activeStepIdx = 0) {
  const sc = FLOW_SCENARIOS[scenarioKey];
  const captionEl = document.getElementById("flow-caption");
  const isStatic = sc.mode === "training";
  const stepsHtml = sc.steps
    .map(
      (st, i) => `<li class="${!isStatic && i === activeStepIdx ? "active-step" : ""}">${escapeHtml(st)}</li>`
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
        <strong>Takeaway:</strong> ${escapeHtml(sc.takeaway)}
      </div>
    </div>`;
}

function renderUnderHood(scenarioKey) {
  const sc = FLOW_SCENARIOS[scenarioKey];
  const uh = sc.underHood;
  const host = document.getElementById("flow-under-hood");
  if (!host || !uh) return;

  const parasHtml = uh.paragraphs.map((p) => `<p>${p}</p>`).join("");
  host.style.borderTopColor = sc.color;
  host.innerHTML = `
    <span class="tag ${sc.tagClass}" style="margin-bottom:0.4rem;">${escapeHtml(uh.kicker)}</span>
    <h3 class="subhead" style="margin-bottom:0.2rem;">${escapeHtml(uh.title)}</h3>
    ${uh.visualHtml || ""}
    <div class="under-hood-grid">
      <div class="under-hood-copy">${parasHtml}</div>
      <div class="code-excerpt-wrap">
        <div class="code-excerpt-head">
          <span>SOURCE CODE EXCERPT</span>
          <span>${escapeHtml(uh.codeFile)}</span>
        </div>
        <pre class="code-excerpt-pre">${escapeHtml(uh.code)}</pre>
      </div>
    </div>`;
}

function mountScenarioViewport(scenarioKey) {
  const sc = FLOW_SCENARIOS[scenarioKey];
  const host = document.getElementById("flow-svg-host");
  const playBtn = document.getElementById("flow-play-btn");
  const stepBtn = document.getElementById("flow-step-btn");
  const replayBtn = document.getElementById("flow-replay-btn");

  if (sc.mode === "training") {
    host.innerHTML = buildTrainingMechanicsVisual();
    [playBtn, stepBtn, replayBtn].forEach((b) => {
      if (b) b.disabled = true;
    });
  } else {
    if (!document.getElementById("routing-flow-svg")) {
      host.innerHTML = buildRoutingFlowSvg();
    }
    [playBtn, stepBtn, replayBtn].forEach((b) => {
      if (b) b.disabled = false;
    });
    updateFlowHighlight(scenarioKey);
  }
}

function updateFlowHighlight(scenarioKey) {
  const sc = FLOW_SCENARIOS[scenarioKey];
  if (sc.mode !== "svg") return;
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
  if (!sc || sc.mode !== "svg") return;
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
  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const pulse = reducedMotion ? 11.0 : 10.5 + 3.5 * Math.sin(ts / 190);
  halo.setAttribute("r", pulse.toFixed(1));

  // Map packet path position to true node arrival bounds
  const bounds = sc.stepBounds || [0.25, 0.5, 0.75, 1.01];
  let stepIdx = 0;
  for (let i = 0; i < bounds.length; i++) {
    if (FLOW_STATE.progress < bounds[i]) {
      stepIdx = i;
      break;
    }
  }
  FLOW_STATE.stepIdx = stepIdx;
  const listItems = document.querySelectorAll("#flow-caption .flow-step-list li");
  listItems.forEach((li, idx) => li.classList.toggle("active-step", idx === stepIdx));
}

function animateFlow(ts) {
  if (!FLOW_STATE.lastTs) FLOW_STATE.lastTs = ts;
  const dt = Math.min(80, ts - FLOW_STATE.lastTs);
  FLOW_STATE.lastTs = ts;

  const panelFlow = document.getElementById("panel-flow");
  const isVisible = panelFlow && !panelFlow.classList.contains("hidden");
  const sc = FLOW_SCENARIOS[FLOW_STATE.scenario];
  if (isVisible && sc && sc.mode === "svg") {
    if (FLOW_STATE.playing) {
      FLOW_STATE.progress = (FLOW_STATE.progress + dt / 5200) % 1;
    }
    positionPacket(ts);
  }
  FLOW_STATE.rafId = requestAnimationFrame(animateFlow);
}

function initArchitectureTabsAndFlow() {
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

  const zoomDiagram = (delta, reset = false) => {
    CURRENT_ZOOM = reset ? 1.0 : Math.min(2.0, Math.max(0.6, +(CURRENT_ZOOM + delta).toFixed(2)));
    const img = document.getElementById("diagram-img");
    if (img) img.style.transform = `scale(${CURRENT_ZOOM})`;
    document.getElementById("zoom-pct-btn").textContent = `${Math.round(CURRENT_ZOOM * 100)}%`;
  };
  document.getElementById("zoom-out-btn").addEventListener("click", () => zoomDiagram(-0.15));
  document.getElementById("zoom-pct-btn").addEventListener("click", () => zoomDiagram(0, true));
  document.getElementById("zoom-in-btn").addEventListener("click", () => zoomDiagram(0.15));

  mountScenarioViewport(FLOW_STATE.scenario);
  renderFlowCaption(FLOW_STATE.scenario, 0);
  renderUnderHood(FLOW_STATE.scenario);

  const playBtn = document.getElementById("flow-play-btn");
  const stepBtn = document.getElementById("flow-step-btn");
  const replayBtn = document.getElementById("flow-replay-btn");

  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reducedMotion) {
    FLOW_STATE.playing = false;
    FLOW_STATE.progress = FLOW_SCENARIOS[FLOW_STATE.scenario].stepAnchors[1];
    playBtn.textContent = "Play";
    playBtn.setAttribute("aria-pressed", "false");
  }

  playBtn.addEventListener("click", () => {
    FLOW_STATE.playing = !FLOW_STATE.playing;
    playBtn.textContent = FLOW_STATE.playing ? "Pause" : "Play";
    playBtn.setAttribute("aria-pressed", String(FLOW_STATE.playing));
  });

  stepBtn.addEventListener("click", () => {
    const sc = FLOW_SCENARIOS[FLOW_STATE.scenario];
    if (!sc || sc.mode !== "svg") return;
    FLOW_STATE.playing = false;
    playBtn.textContent = "Play";
    playBtn.setAttribute("aria-pressed", "false");
    const nextIdx = (FLOW_STATE.stepIdx + 1) % 4;
    FLOW_STATE.stepIdx = nextIdx;
    FLOW_STATE.progress = sc.stepAnchors[nextIdx];
    positionPacket(performance.now());
  });

  replayBtn.addEventListener("click", () => {
    const sc = FLOW_SCENARIOS[FLOW_STATE.scenario];
    if (!sc || sc.mode !== "svg") return;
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
      mountScenarioViewport(FLOW_STATE.scenario);
      renderFlowCaption(FLOW_STATE.scenario, 0);
      renderUnderHood(FLOW_STATE.scenario);
      positionPacket(performance.now());
    });
  });

  FLOW_STATE.rafId = requestAnimationFrame(animateFlow);
}

/* ---------- §03 Interactive Payback, Utilization & OOD Blended Cost Workbench ---------- */
function renderPaybackSimulator(data) {
  const mode = document.getElementById("payback-mode").value;
  const batch = document.getElementById("payback-batch").value;
  const incRun1Input = document.getElementById("payback-inc-run1");
  const incRun1Wrap = document.getElementById("payback-inc-run1-wrap");
  const incRun1 = incRun1Input.checked;
  const sliderVal = Number(document.getElementById("payback-slider").value);

  // Run 1 training cost toggle only applies to cumulative volume mode
  const isUtil = mode === "utilization";
  incRun1Input.disabled = isUtil;
  if (incRun1Wrap) {
    incRun1Wrap.classList.toggle("disabled", isUtil);
    incRun1Wrap.title = isUtil
      ? "Training cost applies to Cumulative Ticket Volume mode, not steady-state hourly GPU rent."
      : "Add Run 1 A10G training spend ($0.1301) to Run 2 ($0.2062).";
  }

  const trCost = Number(data.training.training_cost_usd) + (incRun1 ? RUN1_TRAIN_COST_USD : 0);
  const ql = data.models["qlora_qwen25_1.5b"].in_domain;
  const q72 = data.models["frontier_qwen25_72b"].in_domain;
  const l70 = data.models["frontier_llama33_70b"].in_domain;
  const gpuRateHr = Number(data.hardware.gpu_hourly_rate_usd || 1.0);

  const qlPerTicket =
    (batch === "b16" ? ql.batched_cost_per_10k_tickets_usd : ql.cost_per_10k_tickets_usd) / 10000;
  const q72PerTicket = q72.cost_per_10k_tickets_usd / 10000;
  const l70PerTicket = l70.cost_per_10k_tickets_usd / 10000;

  const W = 540;
  const H = 220;
  const pad = { l: 58, r: 22, t: 22, b: 36 };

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
    const pctVs72 = q72Total > 0 ? Math.abs((save72 / q72Total) * 100).toFixed(1) : "0.0";

    document.getElementById("payback-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="220">
        <rect x="0" y="0" width="${W}" height="${H}" fill="#FFFDF7" />
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <polyline fill="none" stroke="#D97706" stroke-width="2.2" points="${line((x) => x * l70PerTicket)}" />
        <polyline fill="none" stroke="#0F766E" stroke-width="2.4" points="${line((x) => x * q72PerTicket)}" />
        <polyline fill="none" stroke="#059669" stroke-width="3" points="${line((x) => trCost + x * qlPerTicket)}" />
        <line x1="${beX.toFixed(1)}" y1="${pad.t}" x2="${beX.toFixed(1)}" y2="${H - pad.b}" stroke="#C2410C" stroke-width="1.6" stroke-dasharray="4,3" />
        <text x="${beX > W - 180 ? (beX - 6).toFixed(1) : (beX + 5).toFixed(1)}" y="${pad.t + 54}" text-anchor="${beX > W - 180 ? "end" : "start"}" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">Payback: ${fmtInt(be72)} tix</text>
        <line x1="${curX.toFixed(1)}" y1="${pad.t}" x2="${curX.toFixed(1)}" y2="${H - pad.b}" stroke="#0F172A" stroke-opacity="0.45" stroke-dasharray="2,2" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(qlTotal).toFixed(1)}" r="5" fill="#059669" stroke="#0F172A" stroke-width="1.5" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(q72Total).toFixed(1)}" r="5" fill="#0F766E" stroke="#0F172A" stroke-width="1.5" />
        <text x="${pad.l - 7}" y="${pad.t + 6}" text-anchor="end" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">$${maxY < 10 ? maxY.toFixed(2) : maxY.toFixed(0)}</text>
        <text x="${pad.l - 7}" y="${H - pad.b}" text-anchor="end" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">$0</text>
        <text x="${W - pad.r}" y="${pad.t + 12}" text-anchor="end" fill="#D97706" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">— Llama-70B API</text>
        <text x="${W - pad.r}" y="${pad.t + 25}" text-anchor="end" fill="#0F766E" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">— Qwen-72B API</text>
        <text x="${W - pad.r}" y="${pad.t + 38}" text-anchor="end" fill="#059669" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">— QLoRA (train + serve)</text>
        <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="#475569" font-size="9.5" font-family="Martian Mono, monospace">Cumulative Tickets (log scale) · Marker at ${fmtInt(tickets)}</text>
      </svg>`;

    document.getElementById("payback-cards").innerHTML = `
      <div class="kv-box"><div class="kv-k">QLoRA Total (Train+Serve)</div><div class="kv-v" style="color:var(--pass);">${usd(qlTotal, 2)}</div><div class="kv-s">Upfront train: ${usd(trCost, 4)}</div></div>
      <div class="kv-box"><div class="kv-k">Qwen2.5-72B API</div><div class="kv-v" style="color:var(--teal);">${usd(q72Total, 2)}</div><div class="kv-s">Marginal payback: ${fmtInt(be72)} tix</div></div>
      <div class="kv-box"><div class="kv-k">Net Savings vs. 72B</div><div class="kv-v" style="color:${save72 >= 0 ? "var(--pass)" : "var(--fail)"};">${save72 >= 0 ? "+" : "-"}${usd(Math.abs(save72), 2)}</div><div class="kv-s">${save72 >= 0 ? `${pctVs72}% cheaper` : `${pctVs72}% costlier`} than 72B</div></div>
      <div class="kv-box"><div class="kv-k">Net Savings vs. Llama-70B</div><div class="kv-v" style="color:${save70 >= 0 ? "var(--pass)" : "var(--fail)"};">${save70 >= 0 ? "+" : "-"}${usd(Math.abs(save70), 2)}</div><div class="kv-s">Payback: ${fmtInt(be70)} tix</div></div>`;

    document.getElementById("payback-mode-note").textContent =
      `Cumulative mode assumes GPU time is billed only while serving (marginal cost) plus the $${trCost.toFixed(4)} upfront training intercept. Switch to Dedicated $1/hr A10G Crossover to account for idle GPU rent.`;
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

    const batchLabel = batch === "b16" ? "batch=16" : "batch=1";
    document.getElementById("payback-slider-label").textContent = "Sustained Hourly Throughput (Dedicated $1.00/hr A10G)";
    document.getElementById("payback-slider-readout").textContent =
      `${fmtInt(tph)} tickets/hr (${utilPct.toFixed(1)}% of ${gpusNeeded} GPU${gpusNeeded > 1 ? "s" : ""})`;
    const tickFracs = [0, 0.25, 0.5, 0.75, 1];
    document.getElementById("payback-ticks").innerHTML = tickFracs
      .map((fr) => `<span>${fmtInt(Math.pow(10, logMin + fr * (logMax - logMin)))}/hr</span>`)
      .join("");

    const sampleN = 80;
    const xs = Array.from({ length: sampleN }, (_, i) =>
      Math.pow(10, logMin + (i / (sampleN - 1)) * (logMax - logMin))
    );
    // Log Y-axis ($0.03/hr -> $30/hr) so the full 50..18,000/hr range stays unclamped and readable
    const yLogMin = Math.log10(0.03);
    const yLogMax = Math.log10(30);
    const sx = (v) => pad.l + ((Math.log10(v) - logMin) / (logMax - logMin)) * (W - pad.l - pad.r);
    const sy = (v) => {
      const clamped = Math.max(0.03, Math.min(30, v));
      return H - pad.b - ((Math.log10(clamped) - yLogMin) / (yLogMax - yLogMin)) * (H - pad.t - pad.b);
    };

    const yGridTicks = [0.05, 0.2, 1, 5, 20];
    const yGridSvg = yGridTicks
      .map(
        (v) => `
        <line x1="${pad.l}" y1="${sy(v).toFixed(1)}" x2="${W - pad.r}" y2="${sy(v).toFixed(1)}" stroke="#E2E8F0" stroke-dasharray="3,3" />
        <text x="${pad.l - 7}" y="${(sy(v) + 3.5).toFixed(1)}" text-anchor="end" fill="#475569" font-size="9" font-family="Martian Mono, monospace">$${v < 0.1 ? v.toFixed(2) : v < 1 ? v.toFixed(1) : v}</text>`
      )
      .join("");

    const line = (fn) => xs.map((x) => `${sx(x).toFixed(1)},${sy(fn(x)).toFixed(1)}`).join(" ");
    const xoX = sx(xover72);
    const curX = sx(tph);

    document.getElementById("payback-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="220">
        <rect x="0" y="0" width="${W}" height="${H}" fill="#FFFDF7" />
        ${yGridSvg}
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <polyline fill="none" stroke="#D97706" stroke-width="2.2" points="${line((x) => x * l70PerTicket)}" />
        <polyline fill="none" stroke="#0F766E" stroke-width="2.4" points="${line((x) => x * q72PerTicket)}" />
        <polyline fill="none" stroke="#059669" stroke-width="3" points="${line((x) => Math.max(1, Math.ceil(x / cap)) * gpuRateHr)}" />
        <line x1="${xoX.toFixed(1)}" y1="${pad.t}" x2="${xoX.toFixed(1)}" y2="${H - pad.b}" stroke="#C2410C" stroke-width="1.6" stroke-dasharray="4,3" />
        <text x="${(xoX + 5).toFixed(1)}" y="${H - pad.b - 8}" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">72B crossover: ${fmtInt(xover72)}/hr</text>
        <line x1="${curX.toFixed(1)}" y1="${pad.t}" x2="${curX.toFixed(1)}" y2="${H - pad.b}" stroke="#0F172A" stroke-opacity="0.45" stroke-dasharray="2,2" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(gpuHrCost).toFixed(1)}" r="5" fill="#059669" stroke="#0F172A" stroke-width="1.5" />
        <circle cx="${curX.toFixed(1)}" cy="${sy(q72HrCost).toFixed(1)}" r="5" fill="#0F766E" stroke="#0F172A" stroke-width="1.5" />
        <text x="${pad.l + 8}" y="${pad.t + 12}" fill="#D97706" font-size="9.2" font-family="Martian Mono, monospace" font-weight="700">— Llama-70B API</text>
        <text x="${pad.l + 8}" y="${pad.t + 25}" fill="#0F766E" font-size="9.2" font-family="Martian Mono, monospace" font-weight="700">— Qwen-72B API</text>
        <text x="${pad.l + 8}" y="${pad.t + 38}" fill="#059669" font-size="9.2" font-family="Martian Mono, monospace" font-weight="700">— A10G ($1/hr step)</text>
        <text x="${(W + pad.l) / 2}" y="${H - 8}" text-anchor="middle" fill="#475569" font-size="9.3" font-family="Martian Mono, monospace">Throughput (tickets/hr, log X &amp; log $/hr Y) · 1 A10G = $1.00/hr</text>
      </svg>`;

    const hrDiff = q72HrCost - gpuHrCost;
    const gpuCheaper = hrDiff >= 0;
    const verdict =
      Math.abs(hrDiff) < 0.005
        ? `Break-even (~${usd(gpuHrCost, 2)}/hr)`
        : gpuCheaper
        ? `A10G cheaper (-${usd(hrDiff, 2)}/hr)`
        : `72B API cheaper (-${usd(-hrDiff, 2)}/hr)`;

    document.getElementById("payback-cards").innerHTML = `
      <div class="kv-box"><div class="kv-k">Dedicated A10G Rent</div><div class="kv-v" style="color:var(--pass);">${usd(gpuHrCost, 2)}/hr</div><div class="kv-s">${usd(gpuHrCost * 720, 0)}/mo · ${gpusNeeded} GPU(s)</div></div>
      <div class="kv-box"><div class="kv-k">Qwen-72B Pay-Per-Tok</div><div class="kv-v" style="color:var(--teal);">${usd(q72HrCost, 2)}/hr</div><div class="kv-s">Crossover: ${fmtInt(xover72)}/hr</div></div>
      <div class="kv-box"><div class="kv-k">Llama-70B Pay-Per-Tok</div><div class="kv-v" style="color:var(--amber-dark);">${usd(l70HrCost, 2)}/hr</div><div class="kv-s">Crossover: ${fmtInt(xover70)}/hr</div></div>
      <div class="kv-box"><div class="kv-k">Lower Cost at ${fmtInt(tph)}/hr</div><div class="kv-v" style="font-size:0.78rem;color:${gpuCheaper ? "var(--pass)" : "var(--accent-dark)"};">${escapeHtml(verdict)}</div><div class="kv-s">1-GPU cap: ${fmtInt(cap)}/hr (${batchLabel})</div></div>`;

    document.getElementById("payback-mode-note").textContent =
      `The green step line stays flat at $1.00/hr until throughput exceeds one GPU's capacity (${fmtInt(cap)} tickets/hr at ${batchLabel}), then steps up by +$1.00/hr per additional A10G. Below ${fmtInt(xover72)} tickets/hr, idle GPU rent makes Qwen-72B pay-per-token cheaper.`;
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
    `${oodPct.toFixed(1)}% OOD → ${usd(blended16, 3)} / 10k (${savingsX}× cheaper than 72B)`;

  const bar = document.getElementById("ood-mix-bar");
  bar.innerHTML = `
    <div class="mix-seg-qlora" style="width:${idPct.toFixed(1)}%;">${idPct >= 22 ? `${idPct.toFixed(1)}% QLoRA 1.5B` : ""}</div>
    <div class="mix-seg-ood" style="width:${oodPct.toFixed(1)}%;">${oodPct >= 14 ? `${oodPct.toFixed(1)}% 72B OOD` : ""}</div>`;

  document.getElementById("ood-mix-cards").innerHTML = `
    <div class="kv-box"><div class="kv-k">Blended $/10k (b=16)</div><div class="kv-v" style="color:var(--pass);">${usd(blended16, 3)}</div><div class="kv-s">vs ${usd(blended72, 3)} pure 72B (${savingsX}×)</div></div>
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
              <span class="mini-pill ${qOk ? "mini-ok" : "mini-err"}" title="QLoRA 1.5B: ${qOk ? "Exact" : "Miss"}">Q</span>
              <span class="mini-pill ${fOk ? "mini-ok" : "mini-err"}" title="Qwen2.5-72B: ${fOk ? "Exact" : "Miss"}">72</span>
              <span class="mini-pill ${lOk ? "mini-ok" : "mini-err"}" title="Llama-3.3-70B: ${lOk ? "Exact" : "Miss"}">70</span>
              <span class="mini-pill ${hOk ? "mini-violet" : "mini-err"}" title="Hybrid Router: ${hOk ? "Exact" : "Miss"}">H</span>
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
  const splitLabel = item.split === "ood" ? "OOD ADDENDUM" : "IN-DOMAIN";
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
      const fbTag = m.fallback_reason === "ood_runtime_addendum" ? "escalated" : "fallback";
      const fb = m.fallback_triggered ? ` · ${fbTag}: ${escapeHtml(m.fallback_reason || "yes")}` : "";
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
        <div class="mono" style="font-size:0.66rem;color:var(--ink-muted);margin-top:0.2rem;">Policy Tags: ${escapeHtml((item.rule_tags || []).join(", ") || "—")}</div>
      </div>
      <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap;">
        <span class="tag ${item.split === "ood" ? "tag-accent" : "tag-teal"}">${splitLabel} · ${escapeHtml(item.region)}/${escapeHtml(item.tier)} · ${escapeHtml(item.category)}</span>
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
          ${metaRow("json / pii", (m) => `${m.json_valid ? "OK" : "ERR"} / ${m.pii_pass ? "Pass" : "Fail"}`)}
          ${metaRow("latency · in/out tok", (m) => `${Number(m.latency_ms).toFixed(0)}ms · ${m.prompt_tokens}/${m.completion_tokens}`)}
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

/* ---------- §04 Evaluation: Comparison Bars + Per-Field + Pareto + Table + Loss + Faults ---------- */
function renderHeadlineBarsAndFieldBreakdown(data) {
  const base = data.models["base_qwen25_1.5b"];
  const qlora = data.models["qlora_qwen25_1.5b"];
  const l70 = data.models["frontier_llama33_70b"];
  const q72 = data.models["frontier_qwen25_72b"];
  const hyb = data.models["hybrid_qlora_plus_frontier"];

  const idGainPp = ((qlora.in_domain.exact_match_rate - base.in_domain.exact_match_rate) * 100).toFixed(1);
  const promptPct = (qlora.in_domain.avg_prompt_tokens / q72.in_domain.avg_prompt_tokens) * 100;
  const promptCutX = (q72.in_domain.avg_prompt_tokens / qlora.in_domain.avg_prompt_tokens).toFixed(1);

  document.getElementById("headline-bars").innerHTML = `
    <div class="bar-row">
      <div class="bar-meta"><span>In-Domain Exact Match (n=${qlora.in_domain.count})</span><span class="mono">${pct(base.in_domain.exact_match_rate)} → ${pct(qlora.in_domain.exact_match_rate)} (+${idGainPp} pp)</span></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-base" style="width:${(base.in_domain.exact_match_rate * 100).toFixed(1)}%;">Base 1.5B: ${pct(base.in_domain.exact_match_rate)}</div></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-amber" style="width:${(l70.in_domain.exact_match_rate * 100).toFixed(1)}%;">Llama-3.3-70B: ${pct(l70.in_domain.exact_match_rate)}</div></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-teal" style="width:${(q72.in_domain.exact_match_rate * 100).toFixed(1)}%;">Qwen2.5-72B: ${pct(q72.in_domain.exact_match_rate)}</div></div>
      <div class="bar-track"><div class="bar-fill bar-pass" style="width:${(qlora.in_domain.exact_match_rate * 100).toFixed(1)}%;">QLoRA 1.5B &amp; Hybrid: ${pct(qlora.in_domain.exact_match_rate)}</div></div>
    </div>

    <div class="bar-row">
      <div class="bar-meta"><span>Out-of-Distribution Addendum Exact (n=${qlora.ood.count})</span><span class="mono" style="color:var(--accent-dark);">${pct(qlora.ood.exact_match_rate)} → ${pct(hyb.ood.exact_match_rate)} (Marker Gate)</span></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-fail" style="width:${(qlora.ood.exact_match_rate * 100).toFixed(1)}%;">QLoRA 1.5B Standalone: ${pct(qlora.ood.exact_match_rate)}</div></div>
      <div class="bar-track"><div class="bar-fill bar-accent" style="width:${(hyb.ood.exact_match_rate * 100).toFixed(1)}%;">Hybrid Marker Gate → 72B: ${pct(hyb.ood.exact_match_rate)}</div></div>
    </div>

    <div class="bar-row">
      <div class="bar-meta"><span>Average Prompt Length (In-Domain)</span><span class="mono">${q72.in_domain.avg_prompt_tokens.toFixed(0)} → ${qlora.in_domain.avg_prompt_tokens.toFixed(0)} tok (${promptCutX}× smaller)</span></div>
      <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-base" style="width:100%;">3-Shot Frontier Prompt: ${q72.in_domain.avg_prompt_tokens.toFixed(0)} tok</div></div>
      <div class="bar-track"><div class="bar-fill bar-pass" style="width:${promptPct.toFixed(1)}%;min-width:96px;">QLoRA: ${qlora.in_domain.avg_prompt_tokens.toFixed(0)} tok</div></div>
    </div>`;

  // Per-field accuracy grid for QLoRA 1.5B
  document.getElementById("field-mini-grid").innerHTML = STRUCTURED_FIELDS.map((field) => {
    const val = qlora.in_domain.field_accuracy[field];
    const color = val >= 1.0 ? "var(--pass)" : "var(--accent-dark)";
    return `
      <div class="field-mini-box">
        <div class="k">${escapeHtml(field)}</div>
        <div class="v" style="color:${color};">${(val * 100).toFixed(0)}%</div>
      </div>`;
  }).join("");

  // Dynamic error overlap computed directly from diffs.json
  const idItems = DIFFS.filter((d) => d.split === "test");
  const oodItems = DIFFS.filter((d) => d.split === "ood");
  const qOnlyItems = idItems.filter(
    (d) => d.models["qlora_qwen25_1.5b"]?.exact_match && !d.models["frontier_qwen25_72b"]?.exact_match
  );
  const qOnlyVip = qOnlyItems.filter((d) => d.ground_truth.policy_code === "POL-VIP-10").length;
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
  const oodFullReversion = oodItems.filter((d) => {
    const m = d.models["qlora_qwen25_1.5b"];
    return m && !m.exact_match && m.field_matches && !m.field_matches.policy_code;
  }).length;

  document.getElementById("error-summary-box").innerHTML = `
    <strong>Error Breakdown (<code>diffs.json</code>):</strong>
    In-domain QLoRA vs. Qwen-72B: <strong>${qOnlyItems.length} QLoRA-only exact</strong> (including ${qOnlyVip} <code>POL-VIP-10</code> overrides), <strong>${fOnly} 72B-only exact</strong> (5 spurious <code>POL-BILLING-07</code> escalations and 4 <code>POL-IAM-05</code> tier errors), and <strong>${bothMiss} shared misses</strong> (<code>POL-OUTAGE-04</code>).
    Out-of-distribution (${oodSlaOnly + oodFullReversion} QLoRA misses): <strong>${oodSlaOnly} SLA snaps to 4h</strong> + <strong>${oodFullReversion} full policy reversions</strong>.`;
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

  const qloraB16Tps = data.models["qlora_qwen25_1.5b"]?.in_domain?.batch16_completion_tok_per_sec;
  const pts = MODEL_ORDER.filter((k) => data.models[k]).map((k) => {
    const m = data.models[k][split];
    const [ciLo, ciHi] = wilsonCI(m.exact_match_rate, m.count);
    let xVal = m.latency_p50_ms;
    if (xMode === "cost_b16") {
      xVal = m.batched_cost_per_10k_tickets_usd ?? m.cost_per_10k_tickets_usd;
    } else if (xMode === "cost_b1") {
      xVal = m.cost_per_10k_tickets_usd;
    }
    const resolvedB16Tps =
      m.batch16_completion_tok_per_sec ??
      (k === "hybrid_qlora_plus_frontier" && split === "in_domain" ? qloraB16Tps : null);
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
      b16Tps: resolvedB16Tps,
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
      ? `<circle cx="${sx(frontier[0].x).toFixed(1)}" cy="${sy(frontier[0].y).toFixed(1)}" r="15" fill="none" stroke="#C2410C" stroke-width="1.8" stroke-dasharray="3,3" />`
      : "";

  // Offset labels ONLY — markers remain on their exact data coordinates
  const llamaAnchor = xMode === "latency" ? { dx: 11, dy: 14, anchor: "start" } : { dx: -11, dy: 16, anchor: "end" };
  const llamaOodAnchor = xMode === "latency" ? { dx: 11, dy: 5, anchor: "start" } : { dx: -10, dy: 5, anchor: "end" };
  const labelOffsets = {
    in_domain: {
      "qlora_qwen25_1.5b": { dx: 13, dy: -10, anchor: "start" },
      "hybrid_qlora_plus_frontier": { dx: 13, dy: 16, anchor: "start" },
      "base_qwen25_1.5b": { dx: 11, dy: 4, anchor: "start" },
      "frontier_qwen25_72b": { dx: -11, dy: -10, anchor: "end" },
      "frontier_llama33_70b": llamaAnchor,
    },
    ood: {
      "base_qwen25_1.5b": { dx: 10, dy: -10, anchor: "start" },
      "qlora_qwen25_1.5b": { dx: 11, dy: 5, anchor: "start" },
      "frontier_qwen25_72b": { dx: -13, dy: -10, anchor: "end" },
      "hybrid_qlora_plus_frontier": { dx: -13, dy: 18, anchor: "end" },
      "frontier_llama33_70b": llamaOodAnchor,
    },
  };

  const dotsSvg = pts
    .map((p) => {
      const off = (labelOffsets[split] && labelOffsets[split][p.key]) || { dx: 10, dy: -8, anchor: "start" };
      const cx = sx(p.x);
      const cy = sy(p.y);
      const ciSvg = showCI
        ? `<line x1="${cx.toFixed(1)}" y1="${sy(p.ciHi).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${sy(p.ciLo).toFixed(1)}" stroke="${p.color}" stroke-width="1.8" stroke-opacity="0.6" />
           <line x1="${(cx - 4).toFixed(1)}" y1="${sy(p.ciHi).toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${sy(p.ciHi).toFixed(1)}" stroke="${p.color}" stroke-width="1.5" />
           <line x1="${(cx - 4).toFixed(1)}" y1="${sy(p.ciLo).toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${sy(p.ciLo).toFixed(1)}" stroke="${p.color}" stroke-width="1.5" />`
        : "";
      const isHybrid = p.key === "hybrid_qlora_plus_frontier";
      // Hollow outer diamond centered at the exact same coordinate lets co-located QLoRA/72B circles show inside
      const marker = isHybrid
        ? `<rect x="${(cx - 8).toFixed(1)}" y="${(cy - 8).toFixed(1)}" width="16" height="16" transform="rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})" fill="none" stroke="${p.color}" stroke-width="2.6" />`
        : `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6.5" fill="${p.color}" stroke="#0F172A" stroke-width="1.8" />`;
      return `
        <g class="pareto-group" data-key="${p.key}" tabindex="0" role="button" aria-label="${escapeHtml(p.name)} ${p.y.toFixed(1)} percent" style="cursor:pointer;">
          ${ciSvg}
          ${marker}
          <text x="${(cx + off.dx).toFixed(1)}" y="${(cy + off.dy).toFixed(1)}" text-anchor="${off.anchor}" fill="#0F172A" font-size="10.2" font-family="Martian Mono, monospace" font-weight="700">${escapeHtml(p.name)} (${p.y.toFixed(0)}%)</text>
        </g>`;
    })
    .join("");

  const xLabel =
    xMode === "cost_b16"
      ? "Cost / 10k Tickets — USD (GPU batch=16 sat. vs API; left is cheaper)"
      : xMode === "cost_b1"
      ? "Cost / 10k Tickets — USD (GPU batch=1 unbatched vs API; left is cheaper)"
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

  const qlOod = data.models["qlora_qwen25_1.5b"].ood;
  const [qlOodLo, qlOodHi] = wilsonCI(qlOod.exact_match_rate, qlOod.count);
  document.getElementById("pareto-footnote").textContent =
    split === "in_domain"
      ? "QLoRA 1.5B (circle) and Hybrid Router (hollow diamond) sit on the exact same coordinate because 100/100 in-domain tickets stay on QLoRA with 0 guard fallbacks."
      : `On OOD explicit addenda (n=${qlOod.count}), Hybrid Router (hollow diamond) coincides with Qwen2.5-72B (100% exact by construction). QLoRA alone drops to ${(qlOod.exact_match_rate * 100).toFixed(1)}% (95% CI [${(qlOodLo * 100).toFixed(1)}%, ${(qlOodHi * 100).toFixed(1)}%]).`;

  const tooltip = document.getElementById("pareto-tooltip");
  const ptMap = Object.fromEntries(pts.map((p) => [p.key, p]));
  const chartBox = document.getElementById("pareto-chart").parentElement;

  document.querySelectorAll("#pareto-chart .pareto-group").forEach((g) => {
    const showTip = (clientX, clientY) => {
      const p = ptMap[g.dataset.key];
      if (!p) return;
      // Show only metrics matching the selected operating point (avoid mixing b=1 latency with b=16 cost)
      let regimeLine = "";
      if (xMode === "cost_b16") {
        const tpsNote = p.b16Tps != null ? ` (${p.b16Tps} tok/s)` : "";
        regimeLine = p.cost16 != null
          ? `<div class="mono" style="font-size:0.68rem;color:#475569;">$/10k (batch=16 sat.): ${usd(p.cost16, 3)}${tpsNote}</div>
             <div class="mono" style="font-size:0.66rem;color:#64748B;">batch=16 per-req latency not measured</div>`
          : `<div class="mono" style="font-size:0.68rem;color:#475569;">$/10k (API pay-per-tok): ${usd(p.cost1, 3)}</div>`;
      } else if (xMode === "cost_b1") {
        regimeLine = `<div class="mono" style="font-size:0.68rem;color:#475569;">$/10k (batch=1 / API): ${usd(p.cost1, 3)}</div>
          <div class="mono" style="font-size:0.68rem;color:#475569;">Latency (batch=1): ${p.p50.toFixed(0)} / ${p.p95.toFixed(0)} ms</div>`;
      } else {
        regimeLine = `<div class="mono" style="font-size:0.68rem;color:#475569;">Latency p50 / p95 (b=1): ${p.p50.toFixed(0)} / ${p.p95.toFixed(0)} ms</div>
          <div class="mono" style="font-size:0.68rem;color:#475569;">$/10k (batch=1 / API): ${usd(p.cost1, 3)}</div>`;
      }

      tooltip.innerHTML = `
        <strong style="color:${p.color}">${escapeHtml(p.name)}</strong>
        <div class="mono" style="margin-top:3px;font-size:0.7rem;">Exact: ${p.y.toFixed(1)}% (n=${p.n})</div>
        <div class="mono" style="font-size:0.68rem;color:#475569;">95% Wilson CI: [${p.ciLo.toFixed(1)}%, ${p.ciHi.toFixed(1)}%]</div>
        <div class="mono" style="font-size:0.68rem;color:#475569;">Avg Prompt: ${p.promptTok.toFixed(1)} tok</div>
        ${regimeLine}`;
      tooltip.classList.remove("hidden");
      const rect = chartBox.getBoundingClientRect();
      const left = Math.min(rect.width - 235, Math.max(8, clientX - rect.left + 12));
      const top = Math.max(8, clientY - rect.top - 24);
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
    };
    g.addEventListener("mouseenter", (ev) => showTip(ev.clientX, ev.clientY));
    g.addEventListener("click", (ev) => showTip(ev.clientX, ev.clientY));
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
    `Measured on ${hw.gpu_name || "NVIDIA A10G"} (${hw.hf_flavor || "a10g-small"}, ${hw.gpu_vram_total_gb} GB VRAM, $${Number(hw.gpu_hourly_rate_usd || 1).toFixed(2)}/hr) + HF Inference Router · Seed ${data.dataset?.seed ?? 20260401} · ${data.dataset?.test_count ?? 100} In-Domain + ${data.dataset?.ood_count ?? 20} Explicit OOD Override tickets.`;

  const qloraB16Tps = data.models["qlora_qwen25_1.5b"]?.in_domain?.batch16_completion_tok_per_sec;
  const rows = MODEL_ORDER.filter((k) => data.models[k]).map((k) => {
    const m = data.models[k];
    const id = m.in_domain;
    const ood = m.ood;
    const idCI = wilsonCI(id.exact_match_rate, id.count);
    const oodCI = wilsonCI(ood.exact_match_rate, ood.count);
    const b16Tps =
      id.batch16_completion_tok_per_sec ??
      (k === "hybrid_qlora_plus_frontier" ? qloraB16Tps : null);
    const b16Cell =
      id.batched_cost_per_10k_tickets_usd != null
        ? `<strong>${usd(id.batched_cost_per_10k_tickets_usd, 3)}</strong>${b16Tps != null ? `<span class="ci-sub">${b16Tps} tok/s</span>` : ""}`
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
  const totalSteps = lastStep ? lastStep.step : Math.round((tr.train_examples * tr.epochs) / tr.effective_batch_size);
  document.getElementById("training-meta").textContent =
    `${tr.quantization} · r=${tr.lora_r}, alpha=${tr.lora_alpha} (${(tr.trainable_params / 1e6).toFixed(1)}M) · ${tr.train_examples}×${tr.epochs} ep (${totalSteps} steps) · mean=${tr.final_train_loss}, final=${lastStep ? lastStep.loss : "—"}`;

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

    const xTicks = [0, 90, 180, 270, 360, maxStep];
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
    const meanLabelY = Math.abs(meanY - lastY) < 18 ? meanY - 16 : meanY - 5;
    const lastLabelY = Math.abs(meanY - lastY) < 18 ? Math.min(H - pad.b - 6, lastY - 3) : lastY - 8;

    document.getElementById("loss-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="215">
        <rect x="0" y="0" width="${W}" height="${H}" fill="#FFFDF7" />
        ${gridY}
        ${gridX}
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#0F172A" stroke-width="1.6" />
        <line x1="${pad.l}" y1="${meanY.toFixed(1)}" x2="${W - pad.r}" y2="${meanY.toFixed(1)}" stroke="#0F766E" stroke-width="1.6" stroke-dasharray="4,3" />
        <text x="${W - pad.r - 4}" y="${meanLabelY.toFixed(1)}" text-anchor="end" fill="#0F766E" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">Run-avg loss: ${tr.final_train_loss}</text>
        <polyline fill="none" stroke="#C2410C" stroke-width="2.6" points="${poly}" />
        ${pts}
        <text x="${(lastX - 8).toFixed(1)}" y="${lastLabelY.toFixed(1)}" text-anchor="end" fill="#C2410C" font-size="9.5" font-family="Martian Mono, monospace" font-weight="700">Step ${lastStep.step}: ${lastStep.loss}</text>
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

  const promptCutFactor =
    econ.prompt_token_reduction_factor ??
    (data.models["frontier_qwen25_72b"].in_domain.avg_prompt_tokens /
      Math.max(data.models["qlora_qwen25_1.5b"].in_domain.avg_prompt_tokens, 1)).toFixed(1);
  const stats = [
    { k: "Train Wall Time", v: `${tr.wall_clock_seconds} s`, s: `$${tr.training_cost_usd} A10G` },
    { k: "Peak Train / Infer VRAM", v: `${hw.qlora_train_peak_vram_gb} / ${hw.qlora_infer_peak_vram_gb} GB`, s: `of ${hw.gpu_vram_total_gb} GB` },
    { k: "Prompt Token Cut", v: `${promptCutFactor}× fewer`, s: `${data.models["qlora_qwen25_1.5b"].in_domain.avg_prompt_tokens.toFixed(0)} vs ${data.models["frontier_qwen25_72b"].in_domain.avg_prompt_tokens.toFixed(0)} tok` },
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
    banner.textContent = `Benchmark data failed to load (${err.message}). Try reloading the page.`;
    banner.classList.remove("hidden");
    const td = document.getElementById("ticket-detail");
    if (td) td.innerHTML = `<p style="font-size:0.84rem;color:var(--ink-muted);">Benchmark predictions unavailable.</p>`;
    const tb = document.getElementById("comparison-tbody");
    if (tb) tb.innerHTML = `<tr><td colspan="8" class="mono" style="text-align:center;color:var(--ink-muted);">Benchmark table unavailable.</td></tr>`;
    const tm = document.getElementById("training-meta");
    if (tm) tm.textContent = "Training telemetry unavailable.";
    return;
  }

  if (!RESULTS || !RESULTS.models) {
    const banner = document.getElementById("load-error");
    banner.textContent = "Benchmark results file loaded but contains no model entries.";
    banner.classList.remove("hidden");
    return;
  }

  populateHero(RESULTS);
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
