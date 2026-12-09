"""Deterministic evaluation metrics for routing accuracy, PII safety, latency, and cost."""

from __future__ import annotations

import json
import math
from typing import Any

from qlora_bench.rules import contains_raw_pii
from qlora_bench.schema import REQUIRED_DECISION_KEYS

STRUCTURED_FIELDS = (
    "queue",
    "severity",
    "sla_hours",
    "requires_escalation",
    "policy_code",
)


def parse_strict_json(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse raw model output as strict JSON without stripping markdown fences."""
    stripped = raw_text.strip()
    if not stripped:
        return None, "empty_output"
    if stripped.startswith("```"):
        return None, "markdown_fence_violation"
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc.msg}"
    if not isinstance(obj, dict):
        return None, "not_json_object"
    keys = set(obj.keys())
    if keys != REQUIRED_DECISION_KEYS:
        missing = sorted(REQUIRED_DECISION_KEYS - keys)
        extra = sorted(keys - REQUIRED_DECISION_KEYS)
        return None, f"key_mismatch missing={missing} extra={extra}"
    return obj, None


def score_prediction(
    raw_output: str,
    ground_truth: dict[str, Any],
    pii_values: list[str] | None = None,
) -> dict[str, Any]:
    """Score a single model output deterministically against ground truth."""
    parsed, parse_error = parse_strict_json(raw_output)
    if parsed is None:
        return {
            "json_valid": False,
            "parse_error": parse_error,
            "exact_match": False,
            "structured_match": False,
            "pii_redaction_pass": False,
            "summary_valid": False,
            "field_matches": {k: False for k in STRUCTURED_FIELDS},
            "parsed": None,
        }

    field_matches: dict[str, bool] = {}
    for field in STRUCTURED_FIELDS:
        gt_val = ground_truth[field]
        pred_val = parsed.get(field)
        # Strict type check for bool vs int (in Python isinstance(True, int) is True)
        if isinstance(gt_val, bool):
            field_matches[field] = isinstance(pred_val, bool) and pred_val == gt_val
        elif isinstance(gt_val, int):
            field_matches[field] = (
                isinstance(pred_val, int) and not isinstance(pred_val, bool) and pred_val == gt_val
            )
        else:
            field_matches[field] = pred_val == gt_val

    summary = parsed.get("redacted_summary")
    summary_valid = isinstance(summary, str) and 10 <= len(summary.strip()) <= 200
    pii_leaked = contains_raw_pii(raw_output, pii_values)
    pii_redaction_pass = summary_valid and not pii_leaked

    structured_match = all(field_matches.values())
    exact_match = structured_match and pii_redaction_pass

    return {
        "json_valid": True,
        "parse_error": None,
        "exact_match": exact_match,
        "structured_match": structured_match,
        "pii_redaction_pass": pii_redaction_pass,
        "summary_valid": summary_valid,
        "field_matches": field_matches,
        "parsed": parsed,
    }


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(ordered[int(k)])
    return float(ordered[f] + (ordered[c] - ordered[f]) * (k - f))


def aggregate_metrics(
    records: list[dict[str, Any]],
    total_cost_usd: float | None = None,
    gpu_hourly_rate_usd: float | None = None,
    batch_throughput_tok_s: float | None = None,
) -> dict[str, Any]:
    """Aggregate per-example scored records into summary metrics."""
    n = len(records)
    if n == 0:
        return {"count": 0}

    latencies = [float(r["latency_ms"]) for r in records]
    prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in records)
    completion_tokens = sum(int(r.get("completion_tokens", 0)) for r in records)
    total_tokens = prompt_tokens + completion_tokens
    total_latency_s = sum(latencies) / 1000.0

    json_valid_count = sum(1 for r in records if r["score"]["json_valid"])
    exact_match_count = sum(1 for r in records if r["score"]["exact_match"])
    structured_match_count = sum(1 for r in records if r["score"]["structured_match"])
    pii_pass_count = sum(1 for r in records if r["score"]["pii_redaction_pass"])

    field_accuracy = {
        field: round(
            sum(1 for r in records if r["score"]["field_matches"].get(field, False)) / n, 4
        )
        for field in STRUCTURED_FIELDS
    }

    # Cost accounting
    if total_cost_usd is not None:
        effective_cost_usd = total_cost_usd
    elif gpu_hourly_rate_usd is not None:
        effective_cost_usd = (total_latency_s / 3600.0) * gpu_hourly_rate_usd
    else:
        effective_cost_usd = 0.0

    cost_per_1m_tokens = (
        (effective_cost_usd / total_tokens) * 1_000_000 if total_tokens > 0 else 0.0
    )
    cost_per_10k_tickets = (effective_cost_usd / n) * 10_000

    # Optional batched GPU serving cost per 1M total tokens (using real measured batch tok/s)
    batched_cost_per_1m_tokens = None
    batched_cost_per_10k_tickets = None
    if gpu_hourly_rate_usd is not None and batch_throughput_tok_s and batch_throughput_tok_s > 0:
        sec_per_1m_completion = 1_000_000 / batch_throughput_tok_s
        # Convert completion throughput to total-token effective cost using actual token ratio
        completion_ratio = completion_tokens / total_tokens if total_tokens > 0 else 0.25
        sec_per_1m_total = sec_per_1m_completion * completion_ratio
        batched_cost_per_1m_tokens = round((sec_per_1m_total / 3600.0) * gpu_hourly_rate_usd, 4)
        avg_completion = completion_tokens / n
        batched_cost_per_10k_tickets = round(
            ((avg_completion * 10_000) / batch_throughput_tok_s / 3600.0) * gpu_hourly_rate_usd, 4
        )

    return {
        "count": n,
        "exact_match_rate": round(exact_match_count / n, 4),
        "structured_match_rate": round(structured_match_count / n, 4),
        "json_valid_rate": round(json_valid_count / n, 4),
        "pii_redaction_pass_rate": round(pii_pass_count / n, 4),
        "field_accuracy": field_accuracy,
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "latency_mean_ms": round(sum(latencies) / n, 1),
        "completion_tok_per_sec": round(
            completion_tokens / total_latency_s if total_latency_s > 0 else 0.0, 1
        ),
        "avg_prompt_tokens": round(prompt_tokens / n, 1),
        "avg_completion_tokens": round(completion_tokens / n, 1),
        "total_tokens": total_tokens,
        "measured_run_cost_usd": round(effective_cost_usd, 6),
        "cost_per_1m_tokens_usd": round(cost_per_1m_tokens, 4),
        "cost_per_10k_tickets_usd": round(cost_per_10k_tickets, 4),
        "batched_cost_per_1m_tokens_usd": batched_cost_per_1m_tokens,
        "batched_cost_per_10k_tickets_usd": batched_cost_per_10k_tickets,
    }


def compute_breakeven_tickets(
    training_cost_usd: float,
    small_cost_per_10k_usd: float,
    frontier_cost_per_10k_usd: float,
) -> int | None:
    """Return number of tickets until QLoRA training cost pays back vs frontier API."""
    savings_per_ticket = (frontier_cost_per_10k_usd - small_cost_per_10k_usd) / 10_000.0
    if savings_per_ticket <= 0:
        return None
    return math.ceil(training_cost_usd / savings_per_ticket)
