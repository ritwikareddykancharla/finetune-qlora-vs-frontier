"""Unit tests for the 12-rule enterprise SLA routing engine and PII redaction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qlora_bench.rules import (
    contains_raw_pii,
    evaluate_in_domain_rules,
    extract_pii_tokens,
    redact_pii,
)
from qlora_bench.schema import TicketInput


def _make_ticket(**overrides) -> TicketInput:
    base = {
        "ticket_id": "TST-UNIT-1",
        "tenant_tier": "growth",
        "region": "US",
        "category": "support",
        "affected_users": 3,
        "amount_usd": 0,
        "impact_scope": "degraded",
        "quarter_end_freeze": False,
        "vip_account": False,
        "data_exposure": False,
        "subject": "API client issue",
        "body": "Contact alice.patel@northstar.io on ACCT-482910 from 198.51.100.42 (+1-415-555-0194).",
    }
    base.update(overrides)
    return TicketInput(**base)


def test_pii_extraction_and_redaction_roundtrip() -> None:
    raw = "User bob.kim@acme.io on ACCT-991122 from 10.24.5.9 called +1-212-555-0188."
    tokens = extract_pii_tokens(raw)
    assert set(tokens) == {
        "bob.kim@acme.io",
        "ACCT-991122",
        "10.24.5.9",
        "+1-212-555-0188",
    }
    redacted = redact_pii(raw)
    assert "[EMAIL]" in redacted
    assert "[ACCT]" in redacted
    assert "[IP]" in redacted
    assert "[PHONE]" in redacted
    assert not contains_raw_pii(redacted, tokens)


def test_rule1_security_beats_everything() -> None:
    t = _make_ticket(
        category="security",
        region="EU",
        quarter_end_freeze=True,
        vip_account=True,
        data_exposure=True,
    )
    d = evaluate_in_domain_rules(t)
    assert d.queue == "secops-p0"
    assert d.severity == "SEV1"
    assert d.sla_hours == 1
    assert d.requires_escalation is True
    assert d.policy_code == "POL-SEC-01"
    assert not contains_raw_pii(d.redacted_summary)


def test_rule2_eu_data_exposure_overrides_outage() -> None:
    t = _make_ticket(category="outage", region="EU", affected_users=150, data_exposure=True)
    d = evaluate_in_domain_rules(t)
    assert d.queue == "data-privacy"
    assert d.severity == "SEV1"
    assert d.sla_hours == 4
    assert d.requires_escalation is True
    assert d.policy_code == "POL-GDPR-02"


def test_non_eu_privacy_exposure_escalates_to_secops() -> None:
    t = _make_ticket(category="privacy", region="US", data_exposure=True)
    d = evaluate_in_domain_rules(t)
    assert d.queue == "secops-p0"
    assert d.policy_code == "POL-SEC-01"
    assert d.sla_hours == 1


def test_rule4_quarter_end_freeze_overrides_billing() -> None:
    t = _make_ticket(category="billing", amount_usd=200, quarter_end_freeze=True)
    d = evaluate_in_domain_rules(t)
    assert d.queue == "billing-dispute"
    assert d.severity == "SEV2"
    assert d.sla_hours == 4
    assert d.requires_escalation is True
    assert d.policy_code == "POL-FREEZE-09"


@pytest.mark.parametrize(
    ("tier", "users", "vip", "exp_sev", "exp_sla", "exp_esc"),
    [
        ("starter", 100, False, "SEV1", 1, True),
        ("enterprise", 25, False, "SEV1", 1, True),
        ("enterprise", 24, False, "SEV2", 4, True),
        ("growth", 10, True, "SEV2", 4, True),
        ("growth", 10, False, "SEV2", 4, False),
        ("starter", 9, False, "SEV3", 12, False),
    ],
)
def test_rule5_outage_boundaries(
    tier: str, users: int, vip: bool, exp_sev: str, exp_sla: int, exp_esc: bool
) -> None:
    t = _make_ticket(category="outage", tenant_tier=tier, affected_users=users, vip_account=vip)
    d = evaluate_in_domain_rules(t)
    assert d.queue == "infra-sre"
    assert d.policy_code == "POL-OUTAGE-04"
    assert d.severity == exp_sev
    assert d.sla_hours == exp_sla
    assert d.requires_escalation is exp_esc


def test_rule6_identity_boundaries() -> None:
    t_sev1 = _make_ticket(category="identity", tenant_tier="enterprise", affected_users=20)
    d1 = evaluate_in_domain_rules(t_sev1)
    assert (d1.severity, d1.sla_hours, d1.requires_escalation) == ("SEV1", 1, True)

    t_sev2 = _make_ticket(category="identity", tenant_tier="enterprise", affected_users=19, vip_account=False)
    d2 = evaluate_in_domain_rules(t_sev2)
    assert (d2.severity, d2.sla_hours, d2.requires_escalation) == ("SEV2", 4, False)


def test_rule7_vip_overrides_maintenance_and_change() -> None:
    for cat in ("maintenance", "change", "support"):
        t = _make_ticket(category=cat, vip_account=True)
        d = evaluate_in_domain_rules(t)
        assert d.queue == "enterprise-tam"
        assert d.severity == "SEV2"
        assert d.sla_hours == 4
        assert d.requires_escalation is True
        assert d.policy_code == "POL-VIP-10"


def test_checked_in_dataset_integrity_and_sizes() -> None:
    data_dir = Path(__file__).resolve().parents[2] / "bench" / "data"
    train = [json.loads(line) for line in (data_dir / "train.jsonl").read_text().splitlines() if line]
    test = [json.loads(line) for line in (data_dir / "test.jsonl").read_text().splitlines() if line]
    ood = [json.loads(line) for line in (data_dir / "ood.jsonl").read_text().splitlines() if line]

    assert len(train) == 600
    assert len(test) == 100
    assert len(ood) == 20
    # Verify every in-domain ground truth matches deterministic rule engine
    for ex in train[:50] + test:
        ticket = TicketInput.model_validate(ex["ticket"])
        expected = evaluate_in_domain_rules(ticket).model_dump()
        assert ex["ground_truth"] == expected
        assert not contains_raw_pii(ex["ground_truth"]["redacted_summary"], ex["pii_values"])
