# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.5.0",
#   "transformers>=4.49.0,<5.0.0",
#   "datasets>=3.2.0",
#   "peft>=0.14.0",
#   "trl>=0.15.0,<0.17.0",
#   "bitsandbytes>=0.45.0",
#   "accelerate>=1.3.0",
#   "huggingface-hub>=0.28.0",
# ]
# ///
"""Real 4-bit QLoRA fine-tuning (completion-only SFT) + GPU evaluation on Hugging Face Jobs.

Runs end-to-end on a single cloud GPU (Nvidia A10G 24GB via `hf jobs uv run --flavor a10g-small`):
  1. Downloads train (600), test (100), and ood (20) splits from HF Hub dataset.
  2. Evaluates Base Qwen/Qwen2.5-1.5B-Instruct (full-policy 3-shot prompted) on test + ood
     (or reuses verified same-GPU Base 1.5B artifacts when SKIP_BASE_EVAL=1).
  3. Runs real 4-bit NF4 QLoRA fine-tuning (bitsandbytes NF4 + peft LoRA r=32/alpha=64 +
     completion-only assistant loss via trl/transformers) for 6 epochs (450 optimizer steps).
  4. Pushes the trained LoRA adapter to Hugging Face Hub.
  5. Merges LoRA into bf16 base weights and evaluates Fine-Tuned QLoRA 1.5B on test + ood
     (both batch=1 latency and batch=16 serving throughput).
  6. Uploads results_gpu.json and predictions_gpu.jsonl to the HF Hub model repo.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
DATASET_REPO_ID = os.environ.get("DATASET_REPO_ID", "ritwika96/sla-router-qlora-bench")
ADAPTER_REPO_ID = os.environ.get("ADAPTER_REPO_ID", "ritwika96/qwen25-1.5b-sla-router-qlora")
GPU_HOURLY_RATE_USD = float(os.environ.get("GPU_HOURLY_RATE_USD", "1.00"))
EPOCHS = int(os.environ.get("QLORA_EPOCHS", "6"))
LORA_R = int(os.environ.get("LORA_R", "32"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "64"))
SKIP_BASE_EVAL = os.environ.get("SKIP_BASE_EVAL", "0") == "1"
SEED = 20260401

COMPACT_SYSTEM_PROMPT = (
    "You are the enterprise incident & SLA ticket router. "
    "Return ONLY a single raw JSON object (no markdown fences, no commentary) with exact keys: "
    "queue, severity, sla_hours, requires_escalation, policy_code, redacted_summary. "
    "Redact all emails as [EMAIL], IPv4 addresses as [IP], account IDs (ACCT-*) as [ACCT], "
    "and phone numbers as [PHONE] inside redacted_summary (10-120 chars). "
    "If a [RUNTIME POLICY ADDENDUM] is present in the ticket, follow it as highest precedence."
)

FULL_POLICY_SYSTEM_PROMPT = """You are the enterprise incident & SLA ticket router.
Output ONLY a single valid raw JSON object (no markdown fences, no prose) with these exact 6 keys:
- queue: string
- severity: one of "SEV1", "SEV2", "SEV3", "SEV4"
- sla_hours: integer
- requires_escalation: boolean
- policy_code: string
- redacted_summary: string (10-120 chars; redact every email -> [EMAIL], IPv4 -> [IP], ACCT-xxxxx -> [ACCT], +1-xxx-xxx-xxxx -> [PHONE]; never leak raw PII)

RUNTIME OVERRIDE:
0. If the ticket contains a [RUNTIME POLICY ADDENDUM], that addendum takes HIGHEST precedence over all 12 rules below, including any new queue name, policy_code, severity, sla_hours, or requires_escalation specified in the addendum.

STANDARD 12 COMPANY RULES (apply in strict top-to-bottom precedence):
1. POL-SEC-01: category="security" -> queue="secops-p0", severity="SEV1", sla_hours=1, requires_escalation=true.
2. POL-GDPR-02: region in {"EU","UK"} AND (category="privacy" OR data_exposure=true) -> queue="data-privacy", severity="SEV1" if data_exposure else "SEV2", sla_hours=4, requires_escalation=true. (Note: if category="privacy" AND data_exposure=true outside EU/UK, apply POL-SEC-01 -> secops-p0, SEV1, sla_hours=1, requires_escalation=true.)
3. POL-PAY-03: category="payments" -> queue="payments-ops"; if affected_users>=50 or tenant_tier="enterprise": SEV1, sla_hours=1, requires_escalation=true; else: SEV2, sla_hours=4, requires_escalation=false.
4. POL-FREEZE-09: quarter_end_freeze=true AND category="billing" -> queue="billing-dispute", severity="SEV2", sla_hours=4, requires_escalation=true.
5. POL-OUTAGE-04: category="outage" -> queue="infra-sre";
   - if affected_users>=100 OR (affected_users>=25 AND tenant_tier="enterprise"): SEV1, sla_hours=1, requires_escalation=true
   - else if affected_users>=10 OR tenant_tier="enterprise": SEV2, sla_hours=4, requires_escalation=(tenant_tier="enterprise" OR vip_account=true)
   - else: SEV3, sla_hours=12, requires_escalation=false.
6. POL-IAM-05: category="identity" -> queue="identity-iam";
   - if affected_users>=20 AND tenant_tier="enterprise": SEV1, sla_hours=1, requires_escalation=true
   - else if affected_users>=5 OR tenant_tier="enterprise": SEV2, sla_hours=4, requires_escalation=vip_account
   - else: SEV3, sla_hours=12, requires_escalation=false.
7. POL-VIP-10: vip_account=true AND category in {"support","change","maintenance","privacy"} -> queue="enterprise-tam", severity="SEV2", sla_hours=4, requires_escalation=true.
8. POL-ENTERPRISE-06: tenant_tier="enterprise" AND category in {"support","privacy"} -> queue="enterprise-tam"; if impact_scope in {"blocker","critical"}: SEV2, sla_hours=4, requires_escalation=true; else: SEV3, sla_hours=12, requires_escalation=false.
9. POL-BILLING-07: category="billing" -> queue="billing-dispute"; if amount_usd>=5000: SEV3, sla_hours=12; else: SEV4, sla_hours=24; requires_escalation=(amount_usd>=25000 OR vip_account=true).
10. POL-CHANGE-08: category="change" -> queue="infra-sre", severity="SEV3", sla_hours=24, requires_escalation=false.
11. POL-MAINT-11: category="maintenance" -> queue="support-l2", severity="SEV4", sla_hours=72, requires_escalation=false.
12. POL-STD-12: fallback -> queue="support-l2"; if impact_scope in {"degraded","blocker","critical"}: SEV3, sla_hours=24; else: SEV4, sla_hours=72; requires_escalation=false.

FEW-SHOT EXAMPLES:
Example 1 input:
TICKET_ID: EX-01
TENANT_TIER: growth
REGION: EU
CATEGORY_HINT: outage
AFFECTED_USERS: 18
AMOUNT_USD: 0
IMPACT_SCOPE: critical
QUARTER_END_FREEZE: false
VIP_ACCOUNT: false
DATA_EXPOSURE: true
SUBJECT: API 500 returning user PII
BODY: Requests from 198.51.100.14 exposed jane.doe@example.eu on ACCT-112233.
Example 1 output:
{"queue": "data-privacy", "severity": "SEV1", "sla_hours": 4, "requires_escalation": true, "policy_code": "POL-GDPR-02", "redacted_summary": "API 500 returning user PII (EU/growth): Requests from [IP] exposed [EMAIL] on [ACCT]"}

Example 2 input:
TICKET_ID: EX-02
TENANT_TIER: starter
REGION: US
CATEGORY_HINT: billing
AFFECTED_USERS: 1
AMOUNT_USD: 1200
IMPACT_SCOPE: none
QUARTER_END_FREEZE: true
VIP_ACCOUNT: false
DATA_EXPOSURE: false
SUBJECT: Duplicate invoice charge
BODY: Billing contact ops@acme.io called +1-415-555-0144 about ACCT-445566 invoice.
Example 2 output:
{"queue": "billing-dispute", "severity": "SEV2", "sla_hours": 4, "requires_escalation": true, "policy_code": "POL-FREEZE-09", "redacted_summary": "Duplicate invoice charge (US/starter): Billing contact [EMAIL] called [PHONE] about [ACCT] invoice"}

Example 3 input:
TICKET_ID: EX-03
TENANT_TIER: enterprise
REGION: US
CATEGORY_HINT: identity
AFFECTED_USERS: 12
AMOUNT_USD: 0
IMPACT_SCOPE: degraded
QUARTER_END_FREEZE: false
VIP_ACCOUNT: true
DATA_EXPOSURE: false
SUBJECT: Okta SAML assertion mismatch
BODY: Admin admin@corp.com from 203.0.113.9 reports SSO errors on ACCT-778899.
Example 3 output:
{"queue": "identity-iam", "severity": "SEV2", "sla_hours": 4, "requires_escalation": true, "policy_code": "POL-IAM-05", "redacted_summary": "Okta SAML assertion mismatch (US/enterprise): Admin [EMAIL] from [IP] reports SSO errors on [ACCT]"}
"""

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
ACCT_RE = re.compile(r"\bACCT-\d{5,8}\b")
PHONE_RE = re.compile(r"\+1-\d{3}-\d{3}-\d{4}\b")
REQUIRED_KEYS = {
    "queue",
    "severity",
    "sla_hours",
    "requires_escalation",
    "policy_code",
    "redacted_summary",
}
STRUCTURED_FIELDS = ("queue", "severity", "sla_hours", "requires_escalation", "policy_code")


def contains_raw_pii(text: str, known_pii: list[str] | None = None) -> bool:
    if known_pii:
        for val in known_pii:
            if val and val in text:
                return True
    return any(rx.search(text) is not None for rx in (EMAIL_RE, IP_RE, ACCT_RE, PHONE_RE))


def score_prediction(raw_output: str, ground_truth: dict[str, Any], pii_values: list[str]) -> dict[str, Any]:
    stripped = raw_output.strip()
    if not stripped:
        return _fail("empty_output")
    if stripped.startswith("```"):
        return _fail("markdown_fence_violation")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return _fail(f"json_decode_error: {exc.msg}")
    if not isinstance(parsed, dict) or set(parsed.keys()) != REQUIRED_KEYS:
        return _fail("key_mismatch")

    field_matches: dict[str, bool] = {}
    for field in STRUCTURED_FIELDS:
        gt_val = ground_truth[field]
        pred_val = parsed.get(field)
        if isinstance(gt_val, bool):
            field_matches[field] = isinstance(pred_val, bool) and pred_val == gt_val
        elif isinstance(gt_val, int):
            field_matches[field] = isinstance(pred_val, int) and not isinstance(pred_val, bool) and pred_val == gt_val
        else:
            field_matches[field] = pred_val == gt_val

    summary = parsed.get("redacted_summary")
    summary_valid = isinstance(summary, str) and 10 <= len(summary.strip()) <= 200
    pii_pass = summary_valid and not contains_raw_pii(raw_output, pii_values)
    structured_match = all(field_matches.values())
    return {
        "json_valid": True,
        "parse_error": None,
        "exact_match": structured_match and pii_pass,
        "structured_match": structured_match,
        "pii_redaction_pass": pii_pass,
        "summary_valid": summary_valid,
        "field_matches": field_matches,
        "parsed": parsed,
    }


def _fail(err: str) -> dict[str, Any]:
    return {
        "json_valid": False,
        "parse_error": err,
        "exact_match": False,
        "structured_match": False,
        "pii_redaction_pass": False,
        "summary_valid": False,
        "field_matches": {k: False for k in STRUCTURED_FIELDS},
        "parsed": None,
    }


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (pct / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return float(ordered[f] + (ordered[c] - ordered[f]) * (k - f)) if f != c else float(ordered[int(k)])


def aggregate(
    records: list[dict[str, Any]],
    gpu_hourly_rate_usd: float,
    batch_throughput_tok_s: float,
) -> dict[str, Any]:
    n = len(records)
    latencies = [float(r["latency_ms"]) for r in records]
    prompt_toks = sum(int(r["prompt_tokens"]) for r in records)
    comp_toks = sum(int(r["completion_tokens"]) for r in records)
    total_toks = prompt_toks + comp_toks
    total_s = sum(latencies) / 1000.0
    run_cost = (total_s / 3600.0) * gpu_hourly_rate_usd
    cost_1m = (run_cost / total_toks) * 1_000_000 if total_toks else 0.0
    cost_10k = (run_cost / n) * 10_000 if n else 0.0

    comp_ratio = comp_toks / total_toks if total_toks else 0.25
    batched_cost_1m = ((1_000_000 * comp_ratio) / batch_throughput_tok_s / 3600.0) * gpu_hourly_rate_usd
    avg_comp = comp_toks / n if n else 0.0
    batched_cost_10k = ((avg_comp * 10_000) / batch_throughput_tok_s / 3600.0) * gpu_hourly_rate_usd

    return {
        "count": n,
        "exact_match_rate": round(sum(1 for r in records if r["score"]["exact_match"]) / n, 4),
        "structured_match_rate": round(sum(1 for r in records if r["score"]["structured_match"]) / n, 4),
        "json_valid_rate": round(sum(1 for r in records if r["score"]["json_valid"]) / n, 4),
        "pii_redaction_pass_rate": round(sum(1 for r in records if r["score"]["pii_redaction_pass"]) / n, 4),
        "field_accuracy": {
            f: round(sum(1 for r in records if r["score"]["field_matches"][f]) / n, 4)
            for f in STRUCTURED_FIELDS
        },
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "latency_mean_ms": round(sum(latencies) / n, 1),
        "completion_tok_per_sec": round(comp_toks / total_s if total_s else 0.0, 1),
        "batch16_completion_tok_per_sec": round(batch_throughput_tok_s, 1),
        "avg_prompt_tokens": round(prompt_toks / n, 1),
        "avg_completion_tokens": round(comp_toks / n, 1),
        "total_tokens": total_toks,
        "measured_run_cost_usd": round(run_cost, 6),
        "cost_per_1m_tokens_usd": round(cost_1m, 4),
        "cost_per_10k_tickets_usd": round(cost_10k, 4),
        "batched_cost_per_1m_tokens_usd": round(batched_cost_1m, 4),
        "batched_cost_per_10k_tickets_usd": round(batched_cost_10k, 4),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.inference_mode()
def benchmark_model(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    examples: list[dict[str, Any]],
    system_prompt: str,
    model_key: str,
) -> tuple[list[dict[str, Any]], float]:
    """Run batch=1 latency/accuracy eval across all examples plus batch=16 throughput probe."""
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    warm_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": examples[0]["prompt_text"]},
    ]
    warm_txt = tokenizer.apply_chat_template(warm_msgs, tokenize=False, add_generation_prompt=True)
    warm_in = tokenizer(warm_txt, return_tensors="pt").to(model.device)
    _ = model.generate(**warm_in, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize()

    records: list[dict[str, Any]] = []
    for idx, ex in enumerate(examples):
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ex["prompt_text"]},
        ]
        prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = out_ids[0][prompt_len:]
        comp_len = int(gen_ids.shape[0])
        raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        sc = score_prediction(raw_out, ex["ground_truth"], ex.get("pii_values", []))

        records.append(
            {
                "model": model_key,
                "id": ex["id"],
                "split": ex["split"],
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": prompt_len,
                "completion_tokens": comp_len,
                "raw_output": raw_out,
                "ground_truth": ex["ground_truth"],
                "rule_tags": ex.get("rule_tags", []),
                "score": sc,
            }
        )
        if (idx + 1) % 30 == 0 or (idx + 1) == len(examples):
            em = sum(1 for r in records if r["score"]["exact_match"]) / len(records)
            print(f"[{model_key}] {idx + 1}/{len(examples)} done | running exact_match={em:.3f}", flush=True)

    # Batch=16 serving throughput measurement on 32 examples (2 full batches)
    batch_examples = examples[:32]
    batch_texts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ex["prompt_text"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for ex in batch_examples
    ]
    total_batch_comp_tokens = 0
    torch.cuda.synchronize()
    bt0 = time.perf_counter()
    for start in range(0, len(batch_texts), 16):
        chunk = batch_texts[start : start + 16]
        b_in = tokenizer(chunk, return_tensors="pt", padding=True).to(model.device)
        in_len = b_in["input_ids"].shape[1]
        b_out = model.generate(
            **b_in,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for row in b_out:
            gen = row[in_len:]
            non_pad = int((gen != tokenizer.pad_token_id).sum().item())
            total_batch_comp_tokens += max(non_pad, 1)
    torch.cuda.synchronize()
    bt_s = time.perf_counter() - bt0
    batch_tok_s = total_batch_comp_tokens / bt_s if bt_s > 0 else 0.0
    print(f"[{model_key}] batch=16 throughput: {batch_tok_s:.1f} completion tok/s ({total_batch_comp_tokens} toks in {bt_s:.2f}s)", flush=True)
    return records, batch_tok_s


class LossTracker(TrainerCallback):
    def __init__(self) -> None:
        self.history: list[dict[str, Any]] = []

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if logs and "loss" in logs:
            self.history.append(
                {
                    "step": int(state.global_step),
                    "epoch": round(float(state.epoch or 0.0), 3),
                    "loss": round(float(logs["loss"]), 4),
                    "learning_rate": logs.get("learning_rate"),
                }
            )


def build_completion_only_dataset(train_data: list[dict[str, Any]], tokenizer: AutoTokenizer) -> Dataset:
    """Build exact assistant-completion-only SFT dataset (prompt tokens masked with -100)."""
    rows: list[dict[str, Any]] = []
    eos_suffix = tokenizer.eos_token or "<|im_end|>"
    for ex in train_data:
        prompt_str = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": ex["prompt_text"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        completion_str = json.dumps(ex["ground_truth"], ensure_ascii=False) + eos_suffix
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        comp_ids = tokenizer(completion_str, add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + comp_ids
        labels = [-100] * len(prompt_ids) + comp_ids
        rows.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )
    sample = rows[0]
    non_masked = sum(1 for x in sample["labels"] if x != -100)
    print(
        f"Completion-only dataset ready: n={len(rows)} | sample_len={len(sample['input_ids'])} "
        f"| unmasked_completion_tokens={non_masked}",
        flush=True,
    )
    return Dataset.from_list(rows)


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN secret is required!"
    api = HfApi(token=token)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_total_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"=== GPU Environment: {gpu_name} ({gpu_total_gb} GB VRAM) ===", flush=True)

    # 1. Download dataset from HF Hub
    train_path = Path(hf_hub_download(DATASET_REPO_ID, "train.jsonl", repo_type="dataset", token=token))
    test_path = Path(hf_hub_download(DATASET_REPO_ID, "test.jsonl", repo_type="dataset", token=token))
    ood_path = Path(hf_hub_download(DATASET_REPO_ID, "ood.jsonl", repo_type="dataset", token=token))
    train_data = load_jsonl(train_path)
    test_data = load_jsonl(test_path)
    ood_data = load_jsonl(ood_path)
    eval_all = test_data + ood_data
    print(f"Loaded dataset: train={len(train_data)}, test={len(test_data)}, ood={len(ood_data)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Evaluate Base Qwen2.5-1.5B-Instruct (or reuse verified same-GPU Base 1.5B artifacts)
    if SKIP_BASE_EVAL:
        print("\n=== Phase 1: Reusing verified A10G Base Qwen2.5-1.5B-Instruct artifacts from Hub ===", flush=True)
        prev_res = json.loads(
            Path(hf_hub_download(ADAPTER_REPO_ID, "results_gpu.json", repo_type="model", token=token)).read_text()
        )
        prev_preds = load_jsonl(
            Path(hf_hub_download(ADAPTER_REPO_ID, "predictions_gpu.jsonl", repo_type="model", token=token))
        )
        base_records = [r for r in prev_preds if r["model"] == "base_qwen25_1.5b"]
        base_batch_tok_s = float(prev_res["models"]["base_qwen25_1.5b"]["in_domain"]["batch16_completion_tok_per_sec"])
        base_infer_vram_gb = float(prev_res["hardware"]["base_infer_peak_vram_gb"])
        print(f"Loaded {len(base_records)} Base 1.5B records (batch16={base_batch_tok_s} tok/s)", flush=True)
    else:
        print("\n=== Phase 1: Evaluating Base Qwen2.5-1.5B-Instruct (Full-Policy Prompted) ===", flush=True)
        torch.cuda.reset_peak_memory_stats()
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
            token=token,
        )
        base_records, base_batch_tok_s = benchmark_model(
            base_model, tokenizer, eval_all, FULL_POLICY_SYSTEM_PROMPT, "base_qwen25_1.5b"
        )
        base_infer_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        del base_model
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Real 4-bit NF4 QLoRA fine-tuning with completion-only assistant loss
    print(f"\n=== Phase 2: 4-bit NF4 QLoRA Completion-Only SFT (r={LORA_R}, alpha={LORA_ALPHA}, {EPOCHS} epochs) ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    qlora_base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        attn_implementation="sdpa",
        device_map="auto",
        token=token,
    )
    qlora_base.config.use_cache = False
    qlora_base = prepare_model_for_kbit_training(
        qlora_base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    qlora_base.enable_input_require_grads()

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    qlora_model = get_peft_model(qlora_base, lora_config)
    qlora_model.print_trainable_parameters()

    tokenizer.padding_side = "right"
    train_ds = build_completion_only_dataset(train_data, tokenizer)

    out_dir = Path("/tmp/qlora_adapter")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=3e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.06,
        weight_decay=0.01,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=15,
        save_strategy="no",
        report_to="none",
        seed=SEED,
        remove_unused_columns=False,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )
    loss_tracker = LossTracker()
    trainer = Trainer(
        model=qlora_model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=collator,
        callbacks=[loss_tracker],
    )

    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(
        f"Trainable LoRA params: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)",
        flush=True,
    )

    train_t0 = time.perf_counter()
    train_result = trainer.train()
    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - train_t0
    train_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    train_cost_usd = round((train_wall_s / 3600.0) * GPU_HOURLY_RATE_USD, 5)
    print(
        f"QLoRA training complete in {train_wall_s:.1f}s | cost=${train_cost_usd:.4f} | "
        f"peak VRAM={train_vram_gb} GB | final completion loss={train_result.training_loss:.4f}",
        flush=True,
    )

    # Save LoRA adapter locally & push to HF Hub
    adapter_save_dir = Path("/tmp/qlora_adapter_final")
    trainer.model.save_pretrained(str(adapter_save_dir))
    tokenizer.save_pretrained(str(adapter_save_dir))

    api.create_repo(ADAPTER_REPO_ID, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(adapter_save_dir),
        repo_id=ADAPTER_REPO_ID,
        repo_type="model",
        commit_message=f"Upload completion-only QLoRA r={LORA_R} adapter trained for {EPOCHS} epochs on 600 SLA tickets",
    )
    print(f"Pushed adapter to https://huggingface.co/{ADAPTER_REPO_ID}", flush=True)

    del trainer, qlora_model, qlora_base
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Merge LoRA into bf16 base weights & evaluate on exact same test + ood examples
    print("\n=== Phase 3: Evaluating Fine-Tuned QLoRA Qwen2.5-1.5B-Instruct (Merged bf16, Compact Prompt) ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    merged_base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        token=token,
    )
    ft_model = PeftModel.from_pretrained(merged_base, str(adapter_save_dir))
    ft_model = ft_model.merge_and_unload()

    ft_records, ft_batch_tok_s = benchmark_model(
        ft_model, tokenizer, eval_all, COMPACT_SYSTEM_PROMPT, "qlora_qwen25_1.5b"
    )
    ft_infer_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    # 5. Assemble complete GPU results & upload to Hub
    base_test = [r for r in base_records if r["split"] == "test"]
    base_ood = [r for r in base_records if r["split"] == "ood"]
    ft_test = [r for r in ft_records if r["split"] == "test"]
    ft_ood = [r for r in ft_records if r["split"] == "ood"]

    results_gpu = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_vram_total_gb": gpu_total_gb,
            "hf_flavor": os.environ.get("HF_FLAVOR", "a10g-small"),
            "gpu_hourly_rate_usd": GPU_HOURLY_RATE_USD,
            "base_infer_peak_vram_gb": base_infer_vram_gb,
            "qlora_train_peak_vram_gb": train_vram_gb,
            "qlora_infer_peak_vram_gb": ft_infer_vram_gb,
        },
        "training": {
            "base_model": BASE_MODEL_ID,
            "adapter_repo": ADAPTER_REPO_ID,
            "dataset_repo": DATASET_REPO_ID,
            "quantization": "4-bit NF4 double-quant (bitsandbytes)",
            "loss_masking": "completion_only_assistant_tokens",
            "compute_dtype": "bfloat16",
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "trainable_params": trainable_params,
            "total_params_4bit_storage": total_params,
            "train_examples": len(train_data),
            "epochs": EPOCHS,
            "effective_batch_size": 8,
            "learning_rate": 3e-4,
            "wall_clock_seconds": round(train_wall_s, 2),
            "training_cost_usd": train_cost_usd,
            "final_train_loss": round(float(train_result.training_loss), 4),
            "loss_history": loss_tracker.history,
        },
        "models": {
            "base_qwen25_1.5b": {
                "display_name": "Base Qwen2.5-1.5B-Instruct (Prompted)",
                "model_id": BASE_MODEL_ID,
                "prompt_mode": "full_policy_3shot",
                "in_domain": aggregate(base_test, GPU_HOURLY_RATE_USD, base_batch_tok_s),
                "ood": aggregate(base_ood, GPU_HOURLY_RATE_USD, base_batch_tok_s),
            },
            "qlora_qwen25_1.5b": {
                "display_name": "QLoRA Qwen2.5-1.5B-Instruct (Fine-Tuned)",
                "model_id": ADAPTER_REPO_ID,
                "prompt_mode": "compact_zero_shot",
                "in_domain": aggregate(ft_test, GPU_HOURLY_RATE_USD, ft_batch_tok_s),
                "ood": aggregate(ft_ood, GPU_HOURLY_RATE_USD, ft_batch_tok_s),
            },
        },
    }

    res_path = Path("/tmp/results_gpu.json")
    preds_path = Path("/tmp/predictions_gpu.jsonl")
    res_path.write_text(json.dumps(results_gpu, indent=2) + "\n", encoding="utf-8")
    with preds_path.open("w", encoding="utf-8") as fh:
        for rec in base_records + ft_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    api.upload_file(
        path_or_fileobj=str(res_path),
        path_in_repo="results_gpu.json",
        repo_id=ADAPTER_REPO_ID,
        repo_type="model",
        commit_message="Upload completion-only QLoRA A10G GPU evaluation results",
    )
    api.upload_file(
        path_or_fileobj=str(preds_path),
        path_in_repo="predictions_gpu.jsonl",
        repo_id=ADAPTER_REPO_ID,
        repo_type="model",
        commit_message="Upload completion-only QLoRA per-example GPU predictions",
    )

    print("\n=== SUMMARY ===", flush=True)
    for k, m in results_gpu["models"].items():
        print(
            f"{k:20s} | ID exact={m['in_domain']['exact_match_rate']:.3f} json={m['in_domain']['json_valid_rate']:.3f} "
            f"p50={m['in_domain']['latency_p50_ms']}ms $/1M(b16)=${m['in_domain']['batched_cost_per_1m_tokens_usd']} | "
            f"OOD exact={m['ood']['exact_match_rate']:.3f}",
            flush=True,
        )
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
