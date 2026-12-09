# Fine-Tuning a Small Model (Real Cloud-GPU QLoRA) vs. Prompted Frontier Models

Real 4-bit NF4 QLoRA fine-tuning of `Qwen/Qwen2.5-1.5B-Instruct` on a cloud Nvidia A10G GPU (Hugging Face Jobs) benchmarked head-to-head against real prompted frontier models (`Qwen/Qwen2.5-72B-Instruct` and `meta-llama/Llama-3.3-70B-Instruct`) on an enterprise SLA & policy ticket routing task, paired with a production **Hybrid Ticket Router** that uses deterministic OOD detection and strict JSON/PII guardrails to route around fine-tuning rigidity.

- **Trained LoRA Adapter (HF Hub):** [`ritwika96/qwen25-1.5b-sla-router-qlora`](https://huggingface.co/ritwika96/qwen25-1.5b-sla-router-qlora)
- **Benchmark Dataset (HF Hub):** [`ritwika96/sla-router-qlora-bench`](https://huggingface.co/datasets/ritwika96/sla-router-qlora-bench)
- **Cloud GPU Training & Eval Job:** [`ritwika96/6b18f9356c85904311536efa`](https://huggingface.co/jobs/ritwika96/6b18f9356c85904311536efa) (Nvidia A10G 22.3 GB VRAM, `a10g-small`, `$1.00/hr`)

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

- **Training split (`bench/data/train.jsonl`):** 600 seeded examples (`seed=20260401`), balanced at 50 per policy across all 12 rules and compound precedence overrides (e.g., EU `data_exposure` overriding `outage`, `quarter_end_freeze` overriding `billing`, VIP overrides, and exact `affected_users` thresholds).
- **Held-out in-domain test split (`bench/data/test.jsonl`):** 100 examples from disjoint customer domains.
- **Out-of-distribution stress split (`bench/data/ood.jsonl`):** 20 examples introducing 5 unseen `[RUNTIME POLICY ADDENDUM]` rules (`POL-SANCTIONS-13` through `POL-PARTNER-17`) with novel queue names, policy codes, and SLA hours stated inline at inference time.

---

## Architecture

![QLoRA Small Model vs. Prompted Frontier Architecture](doc/architecture.svg)

See [doc/system_design.md](doc/system_design.md) for the full component design, precedence table, sequence diagram, and failure-mode analysis, and [doc/api.md](doc/api.md) for the HTTP API contract.

---

## Head-to-Head Benchmark Results (100% Real GPU + Real API Runs)

All numbers below are loaded directly from [`bench/results/results.json`](bench/results/results.json):
- **Small models (`Base 1.5B`, `QLoRA 1.5B`):** Evaluated on real Nvidia A10G (`a10g-small`, `$1.00/hr`) via Hugging Face Jobs (`bfloat16` weights; QLoRA adapter merged via `merge_and_unload()`). Latency is measured at `batch=1` (`torch.cuda.synchronize()`); batched serving $/1M and $/10k costs use real measured `batch=16` throughput (`388.1` completion tok/s for QLoRA, `214.7` tok/s for Base).
- **Frontier models (`Llama-3.3-70B`, `Qwen2.5-72B`):** Evaluated via real `https://router.huggingface.co/v1/chat/completions` calls with `temperature=0.0`, full 12-rule system prompt + 3 few-shot examples, and real upstream `usage.cost`.

| Model / System | Prompt Mode | Avg Prompt Tokens | ID Exact (n=100) | ID JSON Valid | ID PII Clean | OOD Exact (n=20) | Latency p50 / p95 (ID) | $/1M Tokens (ID) | $/10k Tickets (ID) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base Qwen2.5-1.5B-Instruct** | `full_policy_3shot` | 1,809.0 | 43.0% | 100.0% | 100.0% | 100.0% | 2,350.5 / 2,512.7 ms | $0.0592 (b16) | $1.122 (b16) |
| **QLoRA Qwen2.5-1.5B-Instruct** | `compact_zero_shot` | **274.0** | **88.0%** | **100.0%** | **100.0%** | **55.0%** | 1,993.8 / 2,135.5 ms | **$0.1594 (b16)** | **$0.562 (b16)** |
| **Prompted Llama-3.3-70B-Instruct** | `full_policy_3shot` | 1,724.2 | 83.0% | 99.0% | 99.0% | 100.0% | 1,184.6 / 1,831.2 ms | $0.6230 | $11.243 |
| **Prompted Qwen2.5-72B-Instruct** | `full_policy_3shot` | 1,809.0 | 88.0% | 100.0% | 100.0% | 100.0% | 3,825.0 / 5,810.4 ms | $0.3618 | $6.854 |
| **Hybrid Router (QLoRA + OOD/Guard -> Qwen2.5-72B)** | `hybrid` | 274.0 (ID) | **88.0%** | **100.0%** | **100.0%** | **100.0%** | 1,993.8 / 2,135.5 ms | **$0.1594 (b16)** | **$0.562 (b16)** |

*Single-request (`batch=1`, unbatched HF `generate()`) A10G serving cost for QLoRA 1.5B is `$1.5782/1M` (`$5.563/10k` tickets), still cheaper per ticket than both frontier APIs (`$6.854/10k` and `$11.243/10k`); continuous batching (`batch=16` measured on the same A10G) cuts serving cost to `$0.562/10k` tickets — **12.2x cheaper than Qwen2.5-72B** and **20.0x cheaper than Llama-3.3-70B**.*

### Per-Field In-Domain Accuracy Breakdown (n=100)

| Model | `queue` | `policy_code` | `severity` | `sla_hours` | `requires_escalation` | All 5 + PII Exact |
|---|---:|---:|---:|---:|---:|---:|
| Base Qwen2.5-1.5B-Instruct | 86.0% | 75.0% | 55.0% | 57.0% | 73.0% | 43.0% |
| **QLoRA Qwen2.5-1.5B-Instruct** | **100.0%** | **100.0%** | **93.0%** | **93.0%** | **90.0%** | **88.0%** |
| Prompted Llama-3.3-70B-Instruct | 94.0% | 93.0% | 84.0% | 84.0% | 86.0% | 83.0% |
| Prompted Qwen2.5-72B-Instruct | 97.0% | 97.0% | 91.0% | 91.0% | 90.0% | 88.0% |

QLoRA 1.5B achieved **100.0% accuracy** on both `queue` and `policy_code` (beating 72B's 97.0% and 70B's 94.0%/93.0%) and higher `severity` / `sla_hours` accuracy (93.0% vs. 91.0% / 84.0%), while using **6.6x fewer prompt tokens** (`274` vs. `1,809`).

---

## Real Training Telemetry & Ablation

4-bit NF4 QLoRA (`bitsandbytes` double-quant, `bf16` compute, `paged_adamw_8bit`) on Nvidia A10G (`22.3 GB` VRAM):

| Run | HF Job ID | Loss Masking | LoRA Config | Epochs / Steps | Peak VRAM | Train Time / Cost | Final Loss | ID Exact | OOD Exact |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Run 1 (Ablation) | `6b18f4856c85904311536b09` | Full sequence (unmasked prompt) | `r=16, alpha=32` | 3 / 114 | 3.53 GB | 468.5 s / $0.1301 | 0.5857 | 22.0% | 60.0% |
| **Run 2 (Final)** | [`6b18f9356c85904311536efa`](https://huggingface.co/jobs/ritwika96/6b18f9356c85904311536efa) | **Completion-only (`labels=-100` on prompt)** | **`r=32, alpha=64`** | **6 / 450** | **5.16 GB** | **742.3 s / $0.2062** | **0.0570** | **88.0%** | **55.0%** |

**Why Run 1 failed and Run 2 jumped +66 points:** In Run 1, `SFTTrainer` computed cross-entropy across the entire sequence, spending ~78% of gradient signal trying to predict random ticket prose (emails, IPs, subjects) instead of the 78-token JSON decision. Masking all prompt tokens with `-100` (`build_completion_only_dataset` in [`scripts/train_and_eval_qlora.py`](scripts/train_and_eval_qlora.py)) and training for 450 steps drove completion loss from `0.5857` to `0.0570` and lifted held-out exact match from `22.0%` to `88.0%`.

### Training Break-Even Economics

- **Total training cost:** `$0.2062` (`742.3 s` on Nvidia A10G at `$1.00/hr`).
- **Break-even volume vs. Qwen2.5-72B (`$6.854/10k`):** **328 tickets** (batched QLoRA) or **1,599 tickets** (unbatched `batch=1`).
- **Break-even volume vs. Llama-3.3-70B (`$11.243/10k`):** **194 tickets** (batched QLoRA) or **364 tickets** (unbatched `batch=1`).

---

## When Fine-Tuning Wins vs. When It Doesn't

### Where QLoRA 1.5B Wins
1. **Stable, high-volume structured classification with proprietary rules:** Baking 12 company SLA rules into 36.9M LoRA weights eliminates 1,535 tokens of system prompt per request (**6.6x prompt reduction**), cuts serving cost **12–20x**, and delivers **100% `queue` and `policy_code` accuracy**.
2. **Tight tail latency:** Self-hosted bf16 QLoRA shows `p95 = 2,135 ms` vs. `5,810 ms` on remote Qwen2.5-72B (2.7x tighter tail, with further 4–5x speedup available under vLLM/SGLang paged attention vs. vanilla Hugging Face `generate()`).
3. **Sub-dollar training payback:** At `$0.21` to train, break-even happens within a few hundred production tickets.

### Where Fine-Tuning Loses (and Prompted Frontier Wins)
1. **Runtime policy addenda / unseen labels (OOD rigidity):** On the 20 OOD tickets carrying inline `[RUNTIME POLICY ADDENDUM]` instructions, **Base 1.5B scored 100.0%** and **both 70B/72B frontier models scored 100.0%**, whereas **QLoRA 1.5B collapsed to 55.0%** (especially `sla_hours = 55%` and `queue/policy = 80%`). Fine-tuning over-specialized the 1.5B model to its closed training taxonomy and degraded in-context instruction override.
2. **Rapidly shifting policies:** If routing rules change daily without a retraining CI loop, prompt updates on a 70B/72B model require zero GPU jobs.

### Production Resolution: Hybrid Routing + Guardrails
`HybridTicketRouter` ([`src/qlora_bench/hybrid_router.py`](src/qlora_bench/hybrid_router.py)) combines both regimes:
- Pre-routes any ticket containing `[RUNTIME POLICY ADDENDUM]` directly to `Qwen2.5-72B` (`<0.2 ms` check) -> restores **100.0% OOD accuracy**.
- Runs all standard tickets on QLoRA 1.5B and validates every response with `RoutingValidator` (strict JSON, closed enums, zero raw PII leakage), falling back to Frontier on any violation or timeout.

### Fault-Injection Verification (10 In-Domain Tickets per Mode)

| Injected Fault Mode | Caught by Guard | Recovered Valid JSON | Recovered Exact Match | Recovery Rate |
|---|---:|---:|---:|---:|
| `malformed_json` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |
| `markdown_fence` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |
| `pii_leak` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |
| `timeout` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |
| `invalid_enum` | 10 / 10 | 10 / 10 | 8 / 10 | 100.0% |

*In contrast, `NaivePromptedRouter` ([`src/qlora_bench/baseline/prompted_router.py`](src/qlora_bench/baseline/prompted_router.py)) fails on malformed JSON/timeouts and silently passes raw emails/IPs through on `pii_leak`.*

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.12+, managed with uv)
uv sync

# 2. Run offline unit + integration + fault-injection tests (no GPU or token required)
uv run pytest -v

# 3. Start the FastAPI server and interactive Pareto + diff dashboard
uv run uvicorn qlora_bench.server:app --reload --port 8000
# Open http://localhost:8000
```

### Reproducing the Cloud GPU Fine-Tuning & Frontier Runs

```bash
# Regenerate the seeded 600 / 100 / 20 dataset deterministically
uv run python bench/generate_dataset.py

# Launch real 4-bit QLoRA training + GPU eval on Hugging Face Jobs (requires HF Pro + HF_TOKEN)
hf jobs uv run --flavor a10g-small --timeout 25m --secrets HF_TOKEN \
  --env HF_FLAVOR=a10g-small --env GPU_HOURLY_RATE_USD=1.00 \
  scripts/train_and_eval_qlora.py

# Run real prompted frontier benchmarks via HF Inference Router
uv run python bench/eval_frontier.py

# Download GPU artifacts from HF Hub and aggregate bench/results/results.json
uv run python bench/aggregate_results.py --download
```

### Docker Local Deployment

```bash
docker compose up --build
```
*(Note: `Dockerfile` and `docker-compose.yml` are provided for containerized local deployment; Docker was not installed on the build host, so image build was not executed locally.)*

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
│   ├── rules.py                         # Deterministic 12-rule SLA engine + PII redaction
│   ├── prompts.py                       # Compact (QLoRA) vs. full 12-rule 3-shot (Frontier) prompts
│   ├── metrics.py                       # Exact match, PII safety, latency percentiles, $/1M, break-even
│   ├── validator.py                     # Strict JSON, enum, OOD, and zero-PII guard
│   ├── clients.py                       # HF Router client, real trace replay client, fault injector
│   ├── hybrid_router.py                 # QLoRA fast path + OOD/guardrail fallback to Frontier
│   ├── server.py                        # FastAPI API + static dashboard host
│   └── baseline/prompted_router.py      # Naive single-model baseline router (no guard/fallback)
├── bench/
│   ├── generate_dataset.py              # Seeded (20260401) 600 train / 100 test / 20 OOD generator
│   ├── eval_frontier.py                 # Async HF Router evaluator for Qwen2.5-72B & Llama-3.3-70B
│   ├── aggregate_results.py             # Merges GPU + Frontier + Hybrid + Fault Injection -> results.json
│   ├── data/                            # Checked-in train.jsonl, test.jsonl, ood.jsonl, manifest
│   └── results/                         # Real GPU + Frontier + Hybrid results.json & prediction traces
├── doc/
│   ├── system_design.md
│   ├── api.md
│   ├── excal.py / make_architecture.py
│   ├── architecture.excalidraw
│   └── architecture.svg
├── ui/
│   ├── index.html / styles.css / app.js # Interactive Pareto chart, loss curve, fault table, diff viewer
│   └── data/                            # Bundled results.json & diffs.json for static hosting
└── tests/
    ├── unit/
    └── integration/
```
