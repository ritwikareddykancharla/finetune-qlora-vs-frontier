"""Unit tests for strict JSON scoring, RoutingValidator, aggregation, and break-even economics."""

from __future__ import annotations

import json

from qlora_bench.metrics import (
    aggregate_metrics,
    compute_breakeven_tickets,
    parse_strict_json,
    percentile,
    score_prediction,
)
from qlora_bench.schema import TicketInput
from qlora_bench.validator import RoutingValidator, is_ood_ticket

GROUND_TRUTH = {
    "queue": "infra-sre",
    "severity": "SEV1",
    "sla_hours": 1,
    "requires_escalation": True,
    "policy_code": "POL-OUTAGE-04",
    "redacted_summary": "Elevated 503 error rate (US/enterprise): Traffic from [IP] failed on [ACCT]",
}


def test_parse_strict_json_rejects_fences_and_extra_keys() -> None:
    valid_raw = json.dumps(GROUND_TRUTH)
    parsed, err = parse_strict_json(valid_raw)
    assert err is None
    assert parsed == GROUND_TRUTH

    fenced = f"```json\n{valid_raw}\n```"
    parsed_f, err_f = parse_strict_json(fenced)
    assert parsed_f is None
    assert err_f == "markdown_fence_violation"

    extra = dict(GROUND_TRUTH, extra_field=123)
    parsed_e, err_e = parse_strict_json(json.dumps(extra))
    assert parsed_e is None
    assert err_e and err_e.startswith("key_mismatch")


def test_score_prediction_strict_types_and_pii_leak() -> None:
    ok = score_prediction(json.dumps(GROUND_TRUTH), GROUND_TRUTH, ["ops@acme.io"])
    assert ok["exact_match"] is True
    assert ok["pii_redaction_pass"] is True

    # Bool vs int trap: sla_hours=True must NOT match sla_hours=1
    bool_trap = dict(GROUND_TRUTH, sla_hours=True)
    sc_trap = score_prediction(json.dumps(bool_trap), GROUND_TRUTH, [])
    assert sc_trap["field_matches"]["sla_hours"] is False
    assert sc_trap["exact_match"] is False

    # PII leak must fail exact_match even when all 5 structured fields match
    leaked = dict(GROUND_TRUTH, redacted_summary="Outage reported by ops@acme.io on core API")
    sc_leak = score_prediction(json.dumps(leaked), GROUND_TRUTH, ["ops@acme.io"])
    assert sc_leak["structured_match"] is True
    assert sc_leak["pii_redaction_pass"] is False
    assert sc_leak["exact_match"] is False


def test_validator_enforces_in_domain_enums_and_allows_ood_schema() -> None:
    validator = RoutingValidator()
    in_domain_ticket = TicketInput(
        ticket_id="T-1",
        tenant_tier="enterprise",
        region="US",
        category="outage",
        affected_users=120,
        subject="503 outage",
        body="SRE admin@corp.io reported outage on ACCT-102030.",
    )
    assert is_ood_ticket(in_domain_ticket) is False
    res_ok = validator.validate(json.dumps(GROUND_TRUTH), in_domain_ticket)
    assert res_ok.ok is True

    # Unknown queue rejected for in-domain ticket
    ood_payload = {
        "queue": "legal-hold",
        "severity": "SEV1",
        "sla_hours": 1,
        "requires_escalation": True,
        "policy_code": "POL-SANCTIONS-13",
        "redacted_summary": "Sanctions hold triggered on [ACCT] by [EMAIL]",
    }
    res_reject = validator.validate(json.dumps(ood_payload), in_domain_ticket)
    assert res_reject.ok is False
    assert res_reject.error_code == "schema_validation_error"

    # Same payload accepted when runtime_addendum is present (OOD ticket)
    ood_ticket = in_domain_ticket.model_copy(
        update={"runtime_addendum": "POL-SANCTIONS-13: route to legal-hold"}
    )
    assert is_ood_ticket(ood_ticket) is True
    res_ood = validator.validate(json.dumps(ood_payload), ood_ticket)
    assert res_ood.ok is True


def test_percentile_aggregation_and_breakeven() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    recs = [
        {
            "latency_ms": 100.0,
            "prompt_tokens": 180,
            "completion_tokens": 70,
            "score": score_prediction(json.dumps(GROUND_TRUTH), GROUND_TRUTH, []),
        },
        {
            "latency_ms": 200.0,
            "prompt_tokens": 180,
            "completion_tokens": 70,
            "score": score_prediction("not json", GROUND_TRUTH, []),
        },
    ]
    agg = aggregate_metrics(recs, gpu_hourly_rate_usd=1.0, batch_throughput_tok_s=1000.0)
    assert agg["count"] == 2
    assert agg["exact_match_rate"] == 0.5
    assert agg["json_valid_rate"] == 0.5
    assert agg["batched_cost_per_1m_tokens_usd"] is not None

    # Training cost $0.05, small $0.10/10k, frontier $6.85/10k -> payback in ~75 tickets
    be = compute_breakeven_tickets(0.05, 0.10, 6.85)
    assert be is not None and 70 <= be <= 80
    assert compute_breakeven_tickets(0.05, 10.0, 5.0) is None
