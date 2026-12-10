# System Design: QLoRA Small Model vs. Large Prompted Ticket Router

## 1. Problem & Hypothesis

Enterprise support and incident triage pipelines routinely classify high-volume unstructured tickets into strict JSON routing decisions governed by company-specific SLA tables, precedence overrides, and PII redaction rules. Prompting a 70B–72B open-weight model on every ticket works out of the box, but pays three recurring taxes:

1. **System-prompt token tax:** Repeating a 12-rule policy manual plus 3 few-shot examples consumes `1,724–1,809` prompt tokens on every single ticket.
2. **Tail-latency variance on remote endpoints:** Remote `Qwen2.5-72B` inference shows `p50 = 3,825.0 ms` / `p95 = 5,810.4 ms` across shared providers (though faster managed endpoints like `Llama-3.3-70B` reach `p50 = 1,184.6 ms` / `p95 = 1,831.2 ms`).
3. **Rule-precedence drift:** Even with 3 few-shot examples, prompted 70B/72B models misclassify subtle compound precedence overrides (e.g., `Qwen2.5-72B` misses 3 `POL-VIP-10` overrides).

Fine-tuning a small open-weights model (`Qwen/Qwen2.5-1.5B-Instruct`) with **4-bit NF4 QLoRA** internalizes the 12 static company policies directly into **`36,929,536` trainable LoRA adapter weights** (`r=32, alpha=64`), shrinking the average per-ticket prompt from `1,809.0` to **`274.0` tokens** (**6.6x reduction**). However, fine-tuning introduces a fundamental opposite risk: **in-context instruction rigidity** when temporary runtime policy addenda appear that were absent from the training distribution.

This system measures both sides empirically on real cloud GPU hardware and real HF Inference Router endpoints, then combines them into a **Hybrid Ticket Router**.

> **Benchmark Scope Note:** `src/qlora_bench/rules.py` generates deterministic oracle labels from structured ticket metadata so every model can be scored reproducibly without human-labeling noise. In production, tickets arrive as unstructured email/chat prose without clean structured flags and require abstractive PII-redacted summaries — where an LLM is required.

---

## 2. Architecture

See [architecture.svg](architecture.svg) (generated from [make_architecture.py](make_architecture.py) -> [architecture.excalidraw](architecture.excalidraw), also bundled at `ui/architecture.svg` for static hosting).

### Two-Plane Separation

1. **Offline Training & Benchmark Plane**
   - `bench/generate_dataset.py` produces a seeded (`20260401`) dataset of **600 train**, **100 in-domain test** (disjoint customer domains, shared template family), and **20 explicit runtime-override (OOD) tickets** (5 novel runtime policy addenda × 4 tickets: `POL-SANCTIONS-13` through `POL-PARTNER-17`).
   - `scripts/train_and_eval_qlora.py` runs as a self-contained PEP 723 UV script on Hugging Face Jobs cloud GPU (`a10g-small`, Nvidia A10G **`22.3 GB` VRAM**, `$1.00/hr`, job [`6b18f9356c85904311536efa`](https://huggingface.co/jobs/ritwika96/6b18f9356c85904311536efa)):
     - Evaluates **Base `Qwen2.5-1.5B-Instruct`** (`bfloat16`, full 12-rule + 3-shot prompt, `1,809.0` avg prompt tokens) at `batch=1` latency (`2,350.5 / 2,512.7 ms`) and `batch=16` throughput (`214.7` completion tok/s; peak VRAM `5.52 GB`).
     - Trains **4-bit NF4 double-quant QLoRA** (`bitsandbytes` + `peft` **`r=32, alpha=64, dropout=0.05`** on all 7 attention + MLP projections `q/k/v/o/gate/up/down_proj`, `36,929,536` trainable params over `925,545,984` 4-bit stored base params, completion-only loss masking `labels=-100` on prompt tokens, `paged_adamw_8bit`, cosine LR **`3e-4`**, **6 epochs / 450 steps**, effective batch size **8**, wall-clock **`742.33 s`**, peak train VRAM **`5.16 GB`**, cost **`$0.2062`**, run-average train loss **`0.0570`**, final step-450 loss **`0.0063`**).
     - Pushes adapter weights to Hugging Face Hub (`ritwika96/qwen25-1.5b-sla-router-qlora`).
     - Merges LoRA into `bfloat16` base weights (`merge_and_unload()`) to eliminate serving-time 4-bit dequantization overhead and evaluates on the exact same 120 tickets (`274.0` avg ID prompt tokens, `batch=1` p50/p95 `1,993.8 / 2,135.5 ms`, `batch=16` throughput `388.1` completion tok/s, peak inference VRAM `4.16 GB`).
   - `bench/eval_frontier.py` evaluates **Prompted `Qwen/Qwen2.5-72B-Instruct`** and **Prompted `meta-llama/Llama-3.3-70B-Instruct`** via `https://router.huggingface.co/v1/chat/completions`, capturing real upstream `usage.cost` and end-to-end latency (`0` API errors).
   - `bench/aggregate_results.py` re-scores every raw output with a single deterministic scorer (`qlora_bench.metrics.score_prediction`), evaluates `HybridTicketRouter` over the real recorded traces, runs 5-mode fault injection on 10 in-domain tickets, and emits `bench/results/results.json` plus static `ui/data/` bundles.

2. **Online Hybrid Routing Plane**
   - `HybridTicketRouter` sits behind FastAPI (`POST /api/route`, with `RecordedTraceClient` configured at the measured `$1.00/hr` A10G rate).
   - **Stage 1 (`is_ood_ticket`):** Detects `[RUNTIME POLICY ADDENDUM]` in `<0.2 ms` and routes directly to `Qwen2.5-72B` so the static QLoRA adapter never overrides an explicit temporary runtime policy. *(Production caveat: unlabeled drift without an explicit marker is NOT caught by substring matching and requires confidence/entropy routing or shadow teacher sampling.)*
   - **Stage 2 (`qlora_primary`):** Calls the merged QLoRA 1.5B model with the compact prompt (`274.0` avg total prompt tokens including ticket body).
   - **Stage 3 (`RoutingValidator`):** Enforces strict raw JSON (no markdown fences), exact 6-key schema, closed in-domain enums (`RoutingDecision`) or open OOD schema (`OODRoutingDecision`), and zero raw PII leakage (`email`, `IPv4`, `ACCT-*`, `+1-*`).
   - **Stage 4 (`frontier_fallback`):** On adapter timeout/error or any validator rejection, escalates transparently to `Qwen2.5-72B`, validates the fallback response, and returns a complete structured audit trace.

---

## 3. Request & Fallback Sequence

```mermaid
sequenceDiagram
    participant C as Client
    participant R as HybridTicketRouter
    participant Q as QLoRA 1.5B (bf16 merged, r=32)
    participant V as RoutingValidator
    participant F as Qwen2.5-72B (Prompted)

    C->>R: POST /api/route (TicketInput)
    alt Contains [RUNTIME POLICY ADDENDUM]
        R->>F: Full policy + addendum prompt (1,885.5 avg tok)
        F-->>R: Raw JSON
        R->>V: Validate OOD schema + zero PII
        V-->>R: Accepted
        R-->>C: 200 (status=routed_frontier_ood)
    else In-Domain Ticket
        R->>Q: Compact prompt (274.0 avg tok)
        Q-->>R: Raw JSON
        R->>V: Validate strict enums + zero PII
        alt Valid & PII-clean
            V-->>R: Accepted
            R-->>C: 200 (status=routed_qlora)
        else Malformed JSON / PII leak / Enum error / Timeout
            V-->>R: Rejected (error_code)
            R->>F: Fallback call (full policy + 3-shot, 1,809.0 avg tok)
            F-->>R: Raw JSON
            R->>V: Validate fallback output
            V-->>R: Accepted
            R-->>C: 200 (status=routed_frontier_fallback)
        end
    end
```

---

## 4. Data Model & 12-Rule Precedence Hierarchy

All 12 in-domain policies are implemented deterministically in `src/qlora_bench/rules.py` in strict top-to-bottom precedence:

| Priority | Policy Code | Trigger Condition | Queue | Severity / SLA | Escalation |
|----------|-------------|-------------------|-------|----------------|------------|
| 1 | `POL-SEC-01` | `category=security` (or non-EU/UK privacy + `data_exposure`) | `secops-p0` | `SEV1` / `1h` | `true` |
| 2 | `POL-GDPR-02` | `region in {EU,UK}` AND (`category=privacy` OR `data_exposure`) | `data-privacy` | `SEV1` if exposure else `SEV2` / `4h` | `true` |
| 3 | `POL-PAY-03` | `category=payments` | `payments-ops` | `SEV1`/`1h` if `users>=50` or `enterprise`, else `SEV2`/`4h` | `true` if `SEV1` |
| 4 | `POL-FREEZE-09` | `quarter_end_freeze=true` AND `category=billing` | `billing-dispute` | `SEV2` / `4h` | `true` |
| 5 | `POL-OUTAGE-04` | `category=outage` | `infra-sre` | `SEV1`/`1h`, `SEV2`/`4h`, `SEV3`/`12h` by users+tier | `SEV1` or (`SEV2` & ent/VIP) |
| 6 | `POL-IAM-05` | `category=identity` | `identity-iam` | `SEV1`/`1h`, `SEV2`/`4h`, `SEV3`/`12h` by users+tier | `SEV1` or (`SEV2` & VIP) |
| 7 | `POL-VIP-10` | `vip_account=true` on support/change/maintenance/privacy | `enterprise-tam` | `SEV2` / `4h` | `true` |
| 8 | `POL-ENTERPRISE-06` | `enterprise` on support/privacy | `enterprise-tam` | `SEV2`/`4h` if blocker/critical else `SEV3`/`12h` | `true` if `SEV2` |
| 9 | `POL-BILLING-07` | Standard `billing` | `billing-dispute` | `SEV3`/`12h` if `amount>=5000` else `SEV4`/`24h` | `amount>=25000` or VIP |
| 10 | `POL-CHANGE-08` | `category=change` | `infra-sre` | `SEV3` / `24h` | `false` |
| 11 | `POL-MAINT-11` | `category=maintenance` | `support-l2` | `SEV4` / `72h` | `false` |
| 12 | `POL-STD-12` | General support fallback | `support-l2` | `SEV3`/`24h` if degraded+ else `SEV4`/`72h` | `false` |

---

## 5. Empirical Error & Economic Analysis

### Error Disaggregation (`ui/data/diffs.json`)
- **In-Domain (`n=100`):** QLoRA 1.5B (`88.0%`, 95% CI `[80.2%, 93.0%]`) and `Qwen2.5-72B` (`88.0%`, `[80.2%, 93.0%]`) tie with exact McNemar $p = 1.00$ (`79` both right, `9` QLoRA-only wins, `9` 72B-only wins, `3` shared misses). QLoRA makes **0/100** `queue` or `policy_code` errors; all 12 QLoRA misses are numeric boundary / escalation thresholds (`5` `POL-BILLING-07`, `4` `POL-IAM-05`, `3` `POL-OUTAGE-04`). `Qwen2.5-72B` makes 3 queue/policy precedence errors (`POL-VIP-10`) plus 9 threshold errors across 7 policies.
- **Explicit Runtime-Override OOD (`n=20`):** QLoRA collapses to `55.0%` (`[34.2%, 74.2%]`, McNemar $p = 0.0039$ vs. Base 1.5B and 70B/72B at `100.0%`). Of the 9 misses, **5** snap novel SLA values (`8h`/`6h`) back to memorized `SEV2 -> 4h` (`OOD-0009..0012`, `OOD-0019`), and **4** completely override the addendum with memorized training policies (`OOD-0014, 0015` -> `POL-OUTAGE-04`; `OOD-0017, 0018` -> `POL-STD-12`).

### Serving Utilization & Cost Crossover
- **Measured throughput ceilings (Nvidia A10G `$1.00/hr`):**
  - `batch=16` saturated: `388.1` completion tok/s ÷ `78.5` avg completion tokens ≈ **`17,798` tickets/hr** (`$0.562/10k` marginal).
  - `batch=1` unbatched (`2,002.8 ms` mean): **`1,797` tickets/hr** (`$5.563/10k` marginal).
- **Fixed-instance break-even throughput:** A dedicated `$1.00/hr` (`$720/mo`) A10G beats pay-per-token APIs above **`1,459` tickets/hr** (`8.2%` of `batch=16` capacity) vs. `Qwen2.5-72B` (`$6.854/10k`) and **`889` tickets/hr** (`5.0%` capacity) vs. `Llama-3.3-70B` (`$11.243/10k`). Below those rates (unless using scale-to-zero serverless GPUs or multi-tenant GPU sharing), pay-per-token APIs are cheaper.
- **Blended hybrid cost:** `$/10k = 0.562·(1 - f) + 7.135·f` (`$1.657/10k` at the benchmark's `16.7%` OOD fraction).

---

## 6. Failure Modes & Mitigations

| Failure Mode | Naive Baseline Behavior | Hybrid Router Behavior | Known Residual Risk |
|--------------|-------------------------|------------------------|---------------------|
| Truncated / malformed JSON | Crashes downstream parser or drops ticket | Caught by `parse_strict_json` -> automatic 72B fallback | Relies on fallback availability |
| Markdown code fences (` ```json `) | Strict JSON parser rejects output | Caught by `markdown_fence_violation` -> 72B fallback | None |
| Raw PII leaked in `redacted_summary` | Silently writes unredacted email/IP/ACCT to ticket DB | Caught by `contains_raw_pii` -> rejected & recovered via 72B | Regex-based PII coverage only (unstructured names/addresses need NER) |
| Hallucinated queue/severity/policy | Routes ticket to non-existent queue | Caught by Pydantic `RoutingDecision` -> fallback to 72B | None on closed enums |
| Schema-valid semantic threshold error | Silently misroutes severity / escalation | **Not caught by deterministic guard** (`routed_frontier_fallback=0` on ID split) | Requires calibrated token logprob routing or shadow-eval monitoring |
| Explicit runtime policy addendum (OOD) | QLoRA snaps SLA or ignores addendum (55% exact) | Pre-routed by `is_ood_ticket` directly to `Qwen2.5-72B` (100% by construction) | Does not detect **unlabeled** policy drift |
| Unlabeled production drift | Silent accuracy decay | Not automatically detected in current router | Mitigate in production with confidence thresholds, canary probes, and periodic teacher audits |
| QLoRA adapter timeout / GPU OOM | Request fails with 504 | Caught via `ModelCallResult.error` -> fallback to 72B | Adds primary timeout budget to p99 |
| Simultaneous QLoRA + 72B outage | Undefined | Returns `status="rejected"`, `decision=null`, full trace — never fabricates a route | Downstream dead-letter queue required |
