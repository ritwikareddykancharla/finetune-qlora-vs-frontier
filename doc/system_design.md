# System Design: QLoRA Small Model vs. Prompted Frontier Ticket Router

## 1. Problem & Hypothesis

Enterprise support and incident triage pipelines routinely classify high-volume tickets into strict JSON routing decisions governed by company-specific SLA tables, precedence overrides, and PII redaction rules. Prompting a 70B–72B frontier model on every ticket works out of the box, but pays three recurring taxes:

1. **System-prompt token tax:** Repeating a 12-rule policy manual plus few-shot examples consumes ~1,700–1,900 prompt tokens on every single ticket.
2. **Latency variance:** Remote 70B/72B inference shows 1–6 s p50/p95 latencies across shared providers.
3. **Rule-precedence drift:** Even with 3 few-shot examples, prompted 70B/72B models misclassify subtle compound precedence rules (e.g., VIP overrides on change requests, user-count boundary thresholds).

Fine-tuning a small open-weights model (`Qwen/Qwen2.5-1.5B-Instruct`) with **4-bit NF4 QLoRA** internalizes the 12 static company policies directly into ~18.5M LoRA adapter weights, shrinking the per-ticket prompt to ~200 tokens. However, fine-tuning introduces a fundamental opposite risk: **distribution rigidity** when temporary runtime policy addenda appear that were absent from the training set.

This system measures both sides empirically on real cloud GPU hardware and real frontier inference endpoints, then combines them into a production **Hybrid Ticket Router**.

---

## 2. Architecture

See [architecture.svg](architecture.svg) (generated from [make_architecture.py](make_architecture.py) -> [architecture.excalidraw](architecture.excalidraw)).

### Two-Plane Separation

1. **Offline Training & Benchmark Plane**
   - `bench/generate_dataset.py` produces a seeded (`20260401`) dataset of **600 train**, **100 in-domain test** (disjoint customer domains), and **20 OOD stress tickets** (5 novel runtime policy addenda: `POL-SANCTIONS-13` through `POL-PARTNER-17`).
   - `scripts/train_and_eval_qlora.py` runs as a self-contained PEP 723 UV script on Hugging Face Jobs cloud GPU (`a10g-small`, 24 GB VRAM, `$1.00/hr`):
     - Evaluates **Base `Qwen2.5-1.5B-Instruct`** (bf16, full 12-rule + 3-shot prompt) at batch=1 latency and batch=16 throughput.
     - Trains **4-bit NF4 double-quant QLoRA** (`bitsandbytes` + `peft` `r=16, alpha=32` on all attention + MLP projections + `trl.SFTTrainer`, `paged_adamw_8bit`, cosine LR `2e-4`, 3 epochs, effective batch size 16).
     - Pushes adapter weights to Hugging Face Hub (`ritwika96/qwen25-1.5b-sla-router-qlora`).
     - Merges LoRA into bf16 base weights (`merge_and_unload()`) to eliminate serving-time 4-bit dequantization latency and evaluates on the exact same 120 tickets.
   - `bench/eval_frontier.py` evaluates **Prompted `Qwen/Qwen2.5-72B-Instruct`** and **Prompted `meta-llama/Llama-3.3-70B-Instruct`** via `https://router.huggingface.co/v1/chat/completions`, capturing real upstream `usage.cost` and end-to-end latency.
   - `bench/aggregate_results.py` re-scores every raw output with a single deterministic scorer (`qlora_bench.metrics.score_prediction`), evaluates `HybridTicketRouter` over the real recorded traces, runs 5-mode fault injection, and emits `bench/results/results.json`.

2. **Online Hybrid Routing Plane**
   - `HybridTicketRouter` sits behind FastAPI (`POST /api/route`).
   - **Stage 1 (`is_ood_ticket`):** Detects `[RUNTIME POLICY ADDENDUM]` in <0.2 ms and routes directly to the Frontier model so the static QLoRA adapter never overrides a temporary runtime policy.
   - **Stage 2 (`qlora_primary`):** Calls the merged QLoRA 1.5B model with the compact system prompt.
   - **Stage 3 (`RoutingValidator`):** Enforces strict raw JSON (no markdown fences), exact 6-key schema, closed in-domain enums (`RoutingDecision`) or open OOD schema (`OODRoutingDecision`), and zero raw PII leakage (`email`, `IPv4`, `ACCT-*`, `+1-*`).
   - **Stage 4 (`frontier_fallback`):** On adapter timeout/error or any validator rejection, escalates transparently to Frontier 72B, validates the fallback response, and returns a complete structured audit trace.

---

## 3. Request & Fallback Sequence

```mermaid
sequenceDiagram
    participant C as Client
    participant R as HybridTicketRouter
    participant Q as QLoRA 1.5B (bf16 merged)
    participant V as RoutingValidator
    participant F as Frontier Qwen2.5-72B

    C->>R: POST /api/route (TicketInput)
    alt Contains [RUNTIME POLICY ADDENDUM]
        R->>F: Full policy + addendum prompt
        F-->>R: Raw JSON
        R->>V: Validate OOD schema + zero PII
        V-->>R: Accepted
        R-->>C: 200 (status=routed_frontier_ood)
    else In-Domain Ticket
        R->>Q: Compact prompt (~85 sys tokens)
        Q-->>R: Raw JSON
        R->>V: Validate strict enums + zero PII
        alt Valid & PII-clean
            V-->>R: Accepted
            R-->>C: 200 (status=routed_qlora)
        else Malformed JSON / PII leak / Enum error / Timeout
            V-->>R: Rejected (error_code)
            R->>F: Fallback call (full policy + 3-shot)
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

## 5. Failure Modes & Mitigations

| Failure Mode | Naive Baseline Behavior | Hybrid Router Behavior |
|--------------|-------------------------|------------------------|
| Truncated / malformed JSON | Crashes downstream parser or drops ticket | Caught by `parse_strict_json` -> automatic Frontier fallback |
| Markdown code fences (` ```json `) | Strict JSON parser rejects output | Caught by `markdown_fence_violation` -> automatic Frontier fallback |
| Raw PII leaked in `redacted_summary` | Silently writes unredacted email/IP/ACCT to ticket DB | Caught by `contains_raw_pii` -> rejected & recovered via Frontier |
| Hallucinated queue/severity/policy | Routes ticket to non-existent queue | Caught by Pydantic `RoutingDecision` -> fallback to Frontier |
| QLoRA adapter timeout / GPU OOM | Request fails with 504 | Caught via `ModelCallResult.error` -> fallback to Frontier |
| Unseen runtime policy addendum (OOD) | QLoRA ignores addendum & applies stale static policy | Pre-routed by `is_ood_ticket` directly to Frontier 72B |
| Simultaneous QLoRA + Frontier outage | Undefined | Returns `status="rejected"`, `decision=null`, full trace — never fabricates a route |
