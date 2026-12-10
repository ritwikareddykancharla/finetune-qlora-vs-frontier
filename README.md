# Fine-Tuning a Small Model (Real Cloud-GPU QLoRA) vs. Large Prompted Models

Empirical head-to-head benchmark comparing a **4-bit NF4 QLoRA fine-tuned `Qwen/Qwen2.5-1.5B-Instruct`** (trained and evaluated on a real Nvidia A10G cloud GPU via Hugging Face Jobs) against **large prompted open-weight 70B-class models** (`Qwen/Qwen2.5-72B-Instruct` and `meta-llama/Llama-3.3-70B-Instruct` via the HF Inference Router) on a 12-rule enterprise SLA & PII-redacted ticket routing task — paired with a **Hybrid Ticket Router** that uses explicit runtime-addendum routing and strict JSON/PII guardrails to quantify **where fine-tuning wins and where it breaks**.

- **Trained LoRA Adapter (HF Hub):** [`ritwika96/qwen25-1.5b-sla-router-qlora`](https://huggingface.co/ritwika96/qwen25-1.5b-sla-router-qlora)
- **Benchmark Dataset (HF Hub):** [`ritwika96/sla-router-qlora-bench`](https://huggingface.co/datasets/ritwika96/sla-router-qlora-bench)
- **Cloud GPU Training & Eval Job:** [`ritwika96/6b18f9356c85904311536efa`](https://huggingface.co/jobs/ritwika96/6b18f9356c85904311536efa) (Nvidia A10G `22.3 GB` VRAM, `a10g-small`, `$1.00/hr`)
- **Staff Review & Audit Log:** [`doc/fable52_review.md`](doc/fable52_review.md)

> **20-Second Executive Verdict:** Fine-tuning `Qwen2.5-1.5B` with QLoRA (`$0.2062` A10G train cost; `$0.3363` including Run 1) lifts held-out in-domain exact match from **43.0% -> 88.0%** (95% CI `[80.2%, 93.0%]`, McNemar $p = 2.0 \times 10^{-11}$), statistically indistinguishable from prompted `Qwen2.5-72B` (**88.0%**, $p = 1.00$) and `Llama-3.3-70B` (**83.0%**, $p = 0.405$) at $n=100$, while cutting prompt length **6.6x** (`274.0` vs. `1,809.0` tokens) and achieving **100.0%** `queue` and `policy_code` accuracy. **The catch:** fine-tuning severely degraded in-context instruction override on unseen runtime policy addenda (**55.0%** vs. **100.0%** for both Base 1.5B and 70B/72B, McNemar $p = 0.0039$), and self-hosting a dedicated `$1.00/hr` A10G only beats pay-per-token 72B APIs above **~1,459 pure-ID tickets/hr** sustained throughput (`8.2%` of measured `batch=16` capacity; ~`1,751` total tickets/hr at 16.7% OOD share).

---

## Task: 12-Rule Enterprise Incident & Support Ticket Strict JSON Router

Given an enterprise support or incident ticket (metadata + natural-language body containing raw emails, IPv4 addresses, `ACCT-*` IDs, and phone numbers), the model must emit a single raw JSON object (no markdown fences, exact 6 keys):

```json
{
  "queue": "secops-p0 | billing-dispute | infra-sre | data-privacy | payments-ops | enterprise-tam | identity-iam | support-l2",
  "severity": "SEV1 | SEV2 | SEV3 | SEV4",
  "sla_hours": 1,
  "requires_escalation": true,
  "policy_code": "POL-SEC-01 .. POL-STD-12",
  "redacted_summary": "concise summary with all emails->[EMAIL], IPs->[IP], ACCT-*->[ACCT], phones->[PHONE]"
}
```

- **Training split (`bench/data/train.jsonl`):** 600 seeded examples (`seed=20260401`), balanced at 50 per policy across all 12 rules and compound precedence overrides (e.g., EU `data_exposure` overriding `outage`, `quarter_end_freeze` overriding `billing`, VIP overrides, and exact `affected_users` / `amount_usd` thresholds).
- **Held-out in-domain split (`bench/data/test.jsonl`):** 100 examples from disjoint customer domains.
- **Explicit runtime-override split (`bench/data/ood.jsonl`):** 20 examples (5 unseen addenda × 4 tickets) injecting inline `[RUNTIME POLICY ADDENDUM]` instructions (`POL-SANCTIONS-13` through `POL-PARTNER-17`) with novel queue names, policy codes, and SLA hours stated at inference time.

---

## Architecture

![QLoRA Small Model vs. Prompted Large Model Architecture](doc/architecture.svg)

See [doc/system_design.md](doc/system_design.md) for the full component design, precedence table, sequence diagram, error analysis, and failure-mode analysis, and [doc/api.md](doc/api.md) for the HTTP API contract.

---

## Head-to-Head Benchmark Results (100% Real GPU + Real API Runs)

All measured numbers below come directly from [`bench/results/results.json`](bench/results/results.json). Confidence intervals (Wilson 95%) and paired McNemar exact tests are derived directly from [`ui/data/diffs.json`](ui/data/diffs.json).

- **Small models (`Base 1.5B`, `QLoRA 1.5B`):** Evaluated on a real Nvidia A10G (`a10g-small`, `22.3 GB` VRAM, `$1.00/hr`) via Hugging Face Jobs (`bfloat16` weights; QLoRA adapter merged via `merge_and_unload()`). **Operating points are separated explicitly below:** latency is measured at `batch=1` (`torch.cuda.synchronize()`) using vanilla Hugging Face `generate()`; `batch=16` throughput (`388.1` completion tok/s for QLoRA, `214.7` tok/s for Base) is measured on the same A10G (`batch=16` per-request latency was not measured).
- **Large prompted open-weight models (`Llama-3.3-70B`, `Qwen2.5-72B`):** Evaluated via real `https://router.huggingface.co/v1/chat/completions` calls (`temperature=0.0`), full 12-rule system prompt + 3 few-shot examples, and real upstream `usage.cost`.

### Accuracy & Statistical Comparison

| Model / System | Prompt Mode | Avg Prompt Tokens | ID Exact (n=100) | ID 95% Wilson CI (derived) | ID JSON / PII | Runtime-Override OOD (n=20) | OOD 95% Wilson CI (derived) |
|---|---|---:|---:|---|---:|---:|---|
| **Base Qwen2.5-1.5B-Instruct** | `full_policy_3shot` | 1,809.0 | 43.0% | `[33.7%, 52.8%]` | 100% / 100% | 100.0% | `[83.9%, 100.0%]` |
| **QLoRA Qwen2.5-1.5B-Instruct** | `compact_zero_shot` | **274.0** | **88.0%** | `[80.2%, 93.0%]` | 100% / 100% | **55.0%** | `[34.2%, 74.2%]` |
| **Prompted Llama-3.3-70B-Instruct** | `full_policy_3shot` | 1,724.2 | 83.0% | `[74.5%, 89.1%]` | 99% / 99%* | 100.0% | `[83.9%, 100.0%]` |
| **Prompted Qwen2.5-72B-Instruct** | `full_policy_3shot` | 1,809.0 | 88.0% | `[80.2%, 93.0%]` | 100% / 100% | 100.0% | `[83.9%, 100.0%]` |
| **Hybrid Router (QLoRA + Marker/Guard -> Qwen-72B)** | `hybrid` | 274.0 (ID) / 1,885.5 (OOD) | **88.0%** | `[80.2%, 93.0%]` | 100% / 100% | **100.0%**† | `[83.9%, 100.0%]` |

*\*`Llama-3.3-70B`'s 99% JSON and 99% PII stem from the same single ticket (`TST-0001`, JSON decode error), which fails both checks.*
*†Hybrid OOD accuracy is **100.0% by construction** for explicit `[RUNTIME POLICY ADDENDUM]` tickets because `is_ood_ticket` deterministically forwards that marker to `Qwen2.5-72B` (identical predictions/tokens/cost to the 72B OOD row, +0.1 ms routing overhead). See [Hybrid Router Limitations](#production-resolution-hybrid-routing--guardrails-and-its-limits) for unlabeled drift.*

**Paired exact McNemar tests (derived from `diffs.json`):**
- **ID QLoRA (88%) vs. Base 1.5B (43%):** 48 QLoRA-only wins vs. 3 Base-only wins -> **$p = 1.97 \times 10^{-11}$** (highly significant).
- **ID QLoRA (88%) vs. Qwen2.5-72B (88%):** 9 QLoRA-only wins vs. 9 Qwen-72B-only wins, 3 shared misses -> **$p = 1.00$** (statistically indistinguishable overall, with orthogonal error modes).
- **ID QLoRA (88%) vs. Llama-3.3-70B (83%):** 14 QLoRA-only wins vs. 9 Llama-only wins -> **$p = 0.405$** (statistically indistinguishable at $n=100$).
- **OOD QLoRA (55%) vs. Qwen2.5-72B / Base 1.5B (100%):** 0 QLoRA-only wins vs. 9 Frontier/Base-only wins -> **$p = 0.0039$** (significant in-context override degradation).

### Latency & Cost Comparison (Separated by Operating Point)

| Model / System | Latency p50 / p95 (`batch=1`, ID) | `batch=16` Latency | Marginal $/10k (`batch=1`, ID) | Marginal $/10k (`batch=16` saturated, ID) | Blended $/10k at 16.7% OOD (derived) |
|---|---:|---|---:|---:|---:|
| **Base Qwen2.5-1.5B-Instruct** | 2,350.5 / 2,512.7 ms | Not measured | $6.536 | $1.122 (`214.7` tok/s) | — |
| **QLoRA Qwen2.5-1.5B-Instruct** | 1,993.8 / 2,135.5 ms | Not measured | **$5.563** | **$0.562** (`388.1` tok/s) | — |
| **Prompted Llama-3.3-70B-Instruct** | **1,184.6 / 1,831.2 ms** | API managed | $11.243 | $11.243 (pay-per-token) | $11.205 |
| **Prompted Qwen2.5-72B-Instruct** | 3,825.0 / 5,810.4 ms | API managed | $6.854 | $6.854 (pay-per-token) | $6.901 |
| **Hybrid Router (QLoRA -> Qwen-72B)** | 1,993.8 / 2,135.5 ms (ID) | Not measured | $5.563 (ID) / $7.135 (OOD) | $0.562 (ID) / $7.135 (OOD) | **$1.657** (b16) / $5.825 (b1) |

*(Note: Per-1M-token costs are omitted from the headline comparison because `$/1M` is misleading across 6.6x different prompt lengths — Base 1.5B is `$0.0592/1M` vs. QLoRA's `$0.1594/1M` solely because Base carries 1,809 prompt tokens vs. QLoRA's 274. Exact per-1M figures remain in `results.json`.)*

### Per-Field In-Domain Accuracy & Error Analysis (n=100)

| Model | `queue` | `policy_code` | `severity` | `sla_hours` | `requires_escalation` | All 5 + PII Exact |
|---|---:|---:|---:|---:|---:|---:|
| Base Qwen2.5-1.5B-Instruct | 86.0% | 75.0% | 55.0% | 57.0% | 73.0% | 43.0% |
| **QLoRA Qwen2.5-1.5B-Instruct** | **100.0%** | **100.0%** | 93.0% | 93.0% | 90.0% | 88.0% |
| Prompted Llama-3.3-70B-Instruct | 94.0% | 93.0% | 84.0% | 84.0% | 86.0% | 83.0% |
| Prompted Qwen2.5-72B-Instruct | 97.0% | 97.0% | 91.0% | 91.0% | 90.0% | 88.0% |

**Error analysis from `ui/data/diffs.json` (12 QLoRA misses vs. 12 Qwen-72B misses):**
- **QLoRA 1.5B (12 ID misses, 0 queue/policy errors):** Every single in-domain miss is a numeric boundary / escalation flag error inside just 3 policies:
  - `POL-BILLING-07` (**5 misses**, all `requires_escalation` false positives near the `$25,000` threshold: `TST-0021, 0045, 0057, 0069, 0093`).
  - `POL-IAM-05` (**4 misses**, `affected_users` severity/escalation boundaries: `TST-0018, 0042, 0066, 0078`).
  - `POL-OUTAGE-04` (**3 misses**, `affected_users` boundaries such as `users=99` vs. `>=100`: `TST-0005, 0029, 0053`).
- **Qwen2.5-72B (12 ID misses):** Spread across 7 policies, including **3 full queue/policy precedence failures** on `POL-VIP-10` (`TST-0031, 0055, 0091`) plus 9 threshold/escalation misses. QLoRA and Qwen-72B share only **3 misses** (`TST-0005, 0029, 0053`, all `POL-OUTAGE-04`), showing that fine-tuning mastered rule precedence (`100%` queue/policy) while small-model numeric comparison remains its main bottleneck.
- **QLoRA OOD failures (9 of 20 misses):** Split cleanly into two fine-tuning rigidity mechanisms:
  1. **SLA-value snapping (5/9):** On `POL-AI-AUDIT-15` (`OOD-0009, 0010, 0011, 0012`) and `POL-PARTNER-17` (`OOD-0019`), QLoRA copied the unseen queue and policy code correctly, **but snapped unseen SLA hours (`8h`, `6h`) back to its memorized in-domain `SEV2 -> 4h` mapping**.
  2. **Complete policy-prior override (4/9):** On `POL-DR-TEST-16` (`OOD-0014, 0015`) QLoRA reverted to `POL-OUTAGE-04 / infra-sre / 1h`, and on `POL-PARTNER-17` (`OOD-0017, 0018`) it reverted to `POL-STD-12 / support-l2 / 24h`, ignoring the inline addendum altogether.

---

## Real Training Telemetry: Run 1 vs. Run 2 (Before / After — Confounded Multi-Variable Upgrade)

4-bit NF4 QLoRA (`bitsandbytes` double-quant, `bf16` compute, `paged_adamw_8bit`, all 7 attention + MLP projections) on Nvidia A10G (`22.3 GB` VRAM):

| Run | HF Job ID | Loss Scope | LoRA Config | Epochs / Steps / Eff. Batch / LR | Peak VRAM | Train Time / Cost | Run-Avg Train Loss | Final Step Loss | ID Exact (n=100) | OOD Exact (n=20) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Run 1 (Before) | [`6b18f4856c85904311536b09`](https://huggingface.co/jobs/ritwika96/6b18f4856c85904311536b09) | Full sequence (prompt + completion) | `r=16, alpha=32` | 3 ep / 114 steps / bs=16 / `2e-4` | 3.53 GB | 468.5 s / $0.1301 | 0.5857* | — | 22.0% | 60.0% |
| **Run 2 (Shipped)** | [`6b18f9356c85904311536efa`](https://huggingface.co/jobs/ritwika96/6b18f9356c85904311536efa) | **Completion-only (`labels=-100` on prompt)** | **`r=32, alpha=64`** (`36.9M` params) | **6 ep / 450 steps / bs=8 / `3e-4`** | **5.16 GB** | **742.3 s / $0.2062** | **0.0570*** | **0.0063** (step 450) | **88.0%** | **55.0%** |

**Methodological honesty on the +66 pp jump (22.0% -> 88.0%):**
1. **Confounded comparison (not a single-variable ablation):** Run 1 -> Run 2 simultaneously changed six variables: loss masking (full-sequence -> completion-only), LoRA rank/alpha (`16/32 -> 32/64`), epochs (`3 -> 6`), optimizer steps (`114 -> 450`, 3.9x), learning rate (`2e-4 -> 3e-4`), and effective batch size (`16 -> 8`). Prompt tokens make up **77.7% of sequence tokens** (`274.0 / (274.0 + 78.5)`), so masking prompt tokens removes substantial unrelated prose supervision, while the 3.9x step increase and larger rank also contributed. Isolating loss masking cleanly requires one additional ~`$0.21` control run (Run 2 config with masking disabled).
2. **Non-comparable loss scalars & run-average vs. final step:** `train_result.training_loss` (`0.0570`) is the **mean over all 450 optimizer steps**; the final logged step-450 completion loss is **`0.0063`** (see `results.json`). Run 1's `0.5857` averaged cross-entropy over both prompt and completion tokens and is not directly comparable to Run 2's completion-only loss.
3. **No separate validation split:** `test.jsonl` was used to select Run 2 over Run 1, so `88.0%` reflects model-selection bias across two runs rather than a strictly untouched final holdout.

---

## Cost Model & GPU Utilization Assumptions

Self-hosting a small fine-tuned model vs. calling a pay-per-token API has **two different break-even regimes**:

1. **Marginal training-cost payback (derived from `results.json`):**
   - Run 2 training cost: **`$0.2062`** (`742.33 s` on A10G at `$1.00/hr`); combined Run 1 + Run 2 experiment cost: **`$0.3363`**.
   - At saturated `batch=16` marginal serving cost (`$0.562/10k` vs. Qwen2.5-72B's `$6.854/10k`), Run 2 pays back in **328 tickets** (**535 tickets** including Run 1) — or **194 tickets** vs. Llama-3.3-70B (`$11.243/10k`).
   - At unbatched `batch=1` (`$5.563/10k`), Run 2 pays back in **1,599 tickets** vs. Qwen-72B or **364 tickets** vs. Llama-70B.
2. **Dedicated GPU fixed-instance utilization reality (critical for production sizing):**
   - `$0.562/10k` holds **only if the A10G is saturated at `batch=16`** (`388.1` completion tok/s ÷ `78.5` avg completion tokens ≈ **`17,798` tickets/hr** or `4.94` tickets/s).
   - A dedicated `$1.00/hr` (`$720/month`) A10G bills `$1/hr` even while idle. It beats pay-per-token APIs only above:
     - **~1,459 tickets/hr** (`8.2%` of `batch=16` capacity, or **`~1.05M` tickets/month**) vs. `Qwen2.5-72B` (`$6.854/10k`).
     - **~889 tickets/hr** (`5.0%` of `batch=16` capacity, or **`~640k` tickets/month**) vs. `Llama-3.3-70B` (`$11.243/10k`).
   - At unbatched `batch=1` (ceiling `~1,797` tickets/hr at `2,002.8 ms` mean latency), beating `Qwen2.5-72B` requires **`81.2%` GPU utilization** (`1,459 / 1,797`).
3. **Additional real-world caveats:**
   - **Prompt caching is not modeled** on the API side; caching the static 12-rule prefix (`~1,535` tokens) on providers that discount cached input tokens by 50–90% would narrow the per-ticket API gap and raise the self-hosting crossover volume.
   - **Blended hybrid cost** depends on OOD fraction $f$: `$/10k = 0.562·(1 - f) + 7.135·f` (at the benchmark's `20/120 = 16.7%` OOD mix, blended cost is **`$1.657/10k`** batched, or `$5.825/10k` at `batch=1`).
   - **Evaluation & engineering time** (dataset curation, retraining CI, GPU autoscaling) are excluded from the `$0.21` compute figure.

---

## When Fine-Tuning Wins vs. When It Doesn't

### Where QLoRA 1.5B Wins
1. **High-volume, stable structured policies (`>1,459 tickets/hr` sustained or scale-to-zero serverless GPU):** Baking 12 proprietary SLA rules into 36.9M LoRA weights eliminates `1,535` static system-prompt tokens (**6.6x prompt reduction**), delivers **100.0% `queue` and `policy_code` accuracy**, and lowers marginal serving cost **12.2x** vs. `Qwen2.5-72B` (`$0.562` vs. `$6.854/10k`) and **20.0x** vs. `Llama-3.3-70B` (`$11.243/10k`) at saturated `batch=16`.
2. **Tighter tail latency than remote Qwen2.5-72B:** Even using unoptimized vanilla Hugging Face `generate()`, self-hosted bf16 QLoRA delivers **`p95 = 2,135.5 ms`** vs. **`5,810.4 ms`** on remote `Qwen2.5-72B` (2.7x tighter tail). *(However, `Llama-3.3-70B` on HF Router is faster on both p50 `1,184.6 ms` and p95 `1,831.2 ms`, showing that raw HF `generate()` at `39.2 tok/s` is serving-stack bound.)*

### Where Fine-Tuning Loses (and Prompted Large Models Win)
1. **In-context instruction override / runtime policy addenda:** On the 20 explicit runtime-override tickets (`5` addenda × `4` tickets), **Base 1.5B scored 100.0%** and **both 70B/72B models scored 100.0%**, while **QLoRA 1.5B collapsed to 55.0%** (`p = 0.0039`). Fine-tuning over-specialized the 1.5B adapter to its closed training taxonomy (snapping unseen SLA numbers to `4h` or overriding new policies with memorized queues). *(Note: mixing synthetic runtime-addendum examples into SFT data is a natural next mitigation not yet tested here.)*
2. **Low-volume or rapidly shifting policies (`<1,459 tickets/hr`):** Below the fixed-instance utilization crossover, or when policies change weekly without an automated retraining pipeline, pay-per-token 70B/72B APIs have zero idle GPU cost and instant prompt iteration.

### Production Resolution: Hybrid Routing + Guardrails (and Its Limits)

`HybridTicketRouter` ([`src/qlora_bench/hybrid_router.py`](src/qlora_bench/hybrid_router.py)) combines both regimes:
- **Explicit runtime-addendum pre-route (`is_ood_ticket`):** Detects `[RUNTIME POLICY ADDENDUM]` in `<0.2 ms` and forwards to `Qwen2.5-72B`, restoring **100.0%** accuracy on explicit addenda (`routing_breakdown`: `100` QLoRA, `20` Frontier OOD, `0` Frontier fallback, `0` rejected).
- **Schema & PII guardrail (`RoutingValidator`):** Validates strict raw JSON (no markdown fences), exact 6 keys, closed enums, and zero raw PII leakage, falling back to `Qwen2.5-72B` on violation or timeout.

**Important production limits (honestly noted):**
- **Format guardrails did not catch semantic errors:** `routed_frontier_fallback = 0` on the 100 real in-domain tickets because all 12 QLoRA errors produced schema-valid, PII-clean JSON with wrong numeric/escalation thresholds. Deterministic validators protect **format and PII safety**, not semantic threshold correctness.
- **Marker detection does not solve unlabeled drift:** Real-world OOD drift (new product names, reworded policies, subtle legal escalations without an explicit `[RUNTIME POLICY ADDENDUM]` tag) requires log-probability/entropy confidence routing, shadow disagreement sampling against a 70B+ teacher, and canary evaluation sets.

### Fault-Injection Verification (Same 10 In-Domain Tickets × 5 Fault Modes)

Controlled faults injected into the QLoRA primary path over the first 10 in-domain test tickets (`TST-0001..0010`), verifying `RoutingValidator` interception and fallback to recorded `Qwen2.5-72B` outputs (where 72B achieves `8/10` exact match):

| Injected Fault Mode | Caught by Guard | Valid-JSON Recovery | Recovered Exact Match (via 72B) | Valid-JSON Recovery Rate |
|---|---:|---:|---:|---:|
| `malformed_json` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |
| `markdown_fence` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |
| `pii_leak` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |
| `timeout` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |
| `invalid_enum` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |

*In contrast, `NaivePromptedRouter` ([`src/qlora_bench/baseline/prompted_router.py`](src/qlora_bench/baseline/prompted_router.py)) fails on malformed JSON/timeouts and silently accepts raw emails/IPs on `pii_leak`. Note that these synthetic faults test the exact checks implemented by `RoutingValidator` across the same 10 tickets (hence identical `8/10` exact-match recovery).*

---

## Why an LLM — and Benchmark Limits

- **Why not just run `rules.py`?** In this benchmark, `src/qlora_bench/rules.py` provides deterministic oracle labels from structured ticket fields so every model can be scored reproducibly at zero annotation cost. In production, incoming enterprise support tickets arrive as **unstructured email/Slack/Zendesk prose** without clean structured flags (`data_exposure`, `impact_scope`, `quarter_end_freeze`), and require abstractive PII-redacted summaries — which is where LLMs are required. This benchmark is a **controlled proxy** isolating policy-memorization vs. in-context override dynamics.
- **Known limits to keep in mind:**
  1. **Synthetic template distribution:** Train and test splits use disjoint customer domains but share the same seeded generator (`seed=20260401`); real noisy prose would widen the gap toward larger models unless trained on production logs.
  2. **600-example vs. 3-shot asymmetry:** QLoRA sees 600 labeled examples (50/policy) while prompted 70B/72B models see 3 few-shot examples + full policy manual (no automated prompt optimization like DSPy/GEPA was run on the 70B/72B prompts).
  3. **Unscored summary semantics:** `redacted_summary` is validated for length (`10–200` chars) and zero raw PII leakage, not semantic faithfulness via human/LLM-judge scoring.
  4. **Single seed / single training run:** No multi-seed variance bands are reported; Wilson 95% CIs capture test-sample uncertainty only.

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.12+, managed with uv)
uv sync

# 2. Run offline unit + integration + fault-injection tests (no GPU or token required)
HF_TOKEN="" uv run pytest -v

# 3. Verify static UI JavaScript syntax (zero external build step required)
node --check ui/app.js

# 4. Start the FastAPI server and interactive dashboard
uv run uvicorn qlora_bench.server:app --reload --port 8000
# Open http://localhost:8000
```

### Static AWS CloudFront / S3 Deployment (`ui/`)

The entire `ui/` directory is **100% self-contained static HTML/CSS/JS** with bundled `./data/results.json`, `./data/diffs.json`, and `./architecture.svg` (zero `/api/` calls required, works on S3 + CloudFront root or any sub-path, and identically under local FastAPI):

```bash
# Preview locally as pure static files (no FastAPI backend)
python3 -m http.server 8080 --directory ui
# Open http://localhost:8080
```

### Reproducing the Cloud GPU Fine-Tuning & Prompted Model Runs

```bash
# Regenerate the seeded 600 / 100 / 20 dataset deterministically
uv run python bench/generate_dataset.py

# Launch real 4-bit QLoRA training + GPU eval on Hugging Face Jobs (requires HF Pro + HF_TOKEN)
hf jobs uv run --flavor a10g-small --timeout 25m --secrets HF_TOKEN \
  --env HF_FLAVOR=a10g-small --env GPU_HOURLY_RATE_USD=1.00 \
  scripts/train_and_eval_qlora.py

# Run real prompted 70B/72B benchmarks via HF Inference Router
uv run python bench/eval_frontier.py

# Download GPU artifacts from HF Hub and aggregate bench/results/results.json + ui/data/
uv run python bench/aggregate_results.py --download
```

---

## Repository Layout

```text
finetune-qlora-vs-frontier/
├── README.md
├── LICENSE
├── pyproject.toml / uv.lock
├── Dockerfile / docker-compose.yml
├── .github/workflows/ci.yml
├── scripts/
│   └── train_and_eval_qlora.py          # Self-contained PEP 723 HF Jobs GPU QLoRA + eval script
├── src/qlora_bench/
│   ├── schema.py                        # Strict Pydantic ticket + in-domain/OOD decision schemas
│   ├── rules.py                         # Deterministic 12-rule SLA oracle + PII redaction
│   ├── prompts.py                       # Compact (QLoRA) vs. full 12-rule 3-shot (70B/72B) prompts
│   ├── metrics.py                       # Exact match, PII safety, latency percentiles, $/10k, break-even
│   ├── validator.py                     # Strict JSON, enum, OOD marker, and zero-PII guard
│   ├── clients.py                       # HF Router client, real trace replay client, fault injector
│   ├── hybrid_router.py                 # QLoRA fast path + OOD/guardrail fallback to Qwen2.5-72B
│   ├── server.py                        # FastAPI API + static dashboard host
│   └── baseline/prompted_router.py      # Naive single-model baseline router (no guard/fallback)
├── bench/
│   ├── generate_dataset.py              # Seeded (20260401) 600 train / 100 test / 20 OOD generator
│   ├── eval_frontier.py                 # Async HF Router evaluator for Qwen2.5-72B & Llama-3.3-70B
│   ├── aggregate_results.py             # Merges GPU + 70B/72B + Hybrid + Fault Injection -> results.json
│   ├── data/                            # Checked-in train.jsonl, test.jsonl, ood.jsonl, manifest
│   └── results/                         # Real GPU + 70B/72B + Hybrid results.json & prediction traces
├── doc/
│   ├── system_design.md                 # Architecture, hyperparameters, error analysis, failure modes
│   ├── api.md                           # FastAPI HTTP contract
│   ├── fable52_review.md                # Staff ML Hiring Manager 2-pass audit & fixes
│   ├── excal.py / make_architecture.py
│   ├── architecture.excalidraw
│   └── architecture.svg
├── ui/
│   ├── index.html / styles.css / app.js # Static CloudFront-ready animated flow + Pareto + Payback + Diff UI
│   ├── architecture.svg                 # Bundled architecture SVG for static S3/CloudFront hosting
│   └── data/                            # Bundled results.json & diffs.json (loaded via ./data/...)
└── tests/
    ├── unit/
    └── integration/
```
