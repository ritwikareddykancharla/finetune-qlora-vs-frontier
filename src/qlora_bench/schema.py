"""Strict Pydantic schemas for enterprise incident & support ticket routing."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

QueueName = Literal[
    "secops-p0",
    "billing-dispute",
    "infra-sre",
    "data-privacy",
    "payments-ops",
    "enterprise-tam",
    "identity-iam",
    "support-l2",
]

SeverityLevel = Literal["SEV1", "SEV2", "SEV3", "SEV4"]

PolicyCode = Literal[
    "POL-SEC-01",
    "POL-GDPR-02",
    "POL-PAY-03",
    "POL-OUTAGE-04",
    "POL-IAM-05",
    "POL-ENTERPRISE-06",
    "POL-BILLING-07",
    "POL-CHANGE-08",
    "POL-FREEZE-09",
    "POL-VIP-10",
    "POL-MAINT-11",
    "POL-STD-12",
]

VALID_QUEUES: frozenset[str] = frozenset(
    {
        "secops-p0",
        "billing-dispute",
        "infra-sre",
        "data-privacy",
        "payments-ops",
        "enterprise-tam",
        "identity-iam",
        "support-l2",
    }
)

VALID_SEVERITIES: frozenset[str] = frozenset({"SEV1", "SEV2", "SEV3", "SEV4"})

VALID_SLA_HOURS: frozenset[int] = frozenset({1, 4, 12, 24, 72})

VALID_POLICY_CODES: frozenset[str] = frozenset(
    {
        "POL-SEC-01",
        "POL-GDPR-02",
        "POL-PAY-03",
        "POL-OUTAGE-04",
        "POL-IAM-05",
        "POL-ENTERPRISE-06",
        "POL-BILLING-07",
        "POL-CHANGE-08",
        "POL-FREEZE-09",
        "POL-VIP-10",
        "POL-MAINT-11",
        "POL-STD-12",
    }
)

REQUIRED_DECISION_KEYS: frozenset[str] = frozenset(
    {
        "queue",
        "severity",
        "sla_hours",
        "requires_escalation",
        "policy_code",
        "redacted_summary",
    }
)


class TicketInput(BaseModel):
    """Structured enterprise ticket input fed to the router."""

    ticket_id: str
    tenant_tier: Literal["starter", "growth", "enterprise"]
    region: Literal["US", "EU", "UK", "APAC"]
    category: Literal[
        "security",
        "privacy",
        "payments",
        "outage",
        "identity",
        "billing",
        "change",
        "maintenance",
        "support",
    ]
    affected_users: int = Field(ge=0)
    amount_usd: int = Field(default=0, ge=0)
    impact_scope: Literal["none", "degraded", "blocker", "critical"] = "degraded"
    quarter_end_freeze: bool = False
    vip_account: bool = False
    data_exposure: bool = False
    subject: str
    body: str
    runtime_addendum: str | None = None


class RoutingDecision(BaseModel):
    """Strict in-domain routing JSON output."""

    model_config = ConfigDict(extra="forbid")

    queue: QueueName
    severity: SeverityLevel
    sla_hours: Literal[1, 4, 12, 24, 72]
    requires_escalation: bool
    policy_code: PolicyCode
    redacted_summary: str = Field(min_length=10, max_length=200)


class OODRoutingDecision(BaseModel):
    """Schema allowing novel queues/policies/SLAs introduced by runtime addenda."""

    model_config = ConfigDict(extra="forbid")

    queue: str = Field(min_length=2, max_length=40)
    severity: SeverityLevel
    sla_hours: int = Field(ge=1, le=168)
    requires_escalation: bool
    policy_code: str = Field(min_length=4, max_length=32)
    redacted_summary: str = Field(min_length=10, max_length=200)


class DatasetExample(BaseModel):
    """Single train/test/OOD benchmark record."""

    id: str
    split: Literal["train", "test", "ood"]
    ticket: TicketInput
    prompt_text: str
    ground_truth: dict[str, Any]
    pii_values: list[str] = Field(default_factory=list)
    rule_tags: list[str] = Field(default_factory=list)
