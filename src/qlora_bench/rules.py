"""Deterministic 12-rule enterprise SLA/policy routing engine and PII redaction."""

from __future__ import annotations

import re

from qlora_bench.schema import RoutingDecision, TicketInput

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
ACCT_RE = re.compile(r"\bACCT-\d{5,8}\b")
PHONE_RE = re.compile(r"\+1-\d{3}-\d{3}-\d{4}\b")


def redact_pii(text: str) -> str:
    """Replace emails, IPv4 addresses, account IDs, and US phone numbers with fixed tags."""
    out = EMAIL_RE.sub("[EMAIL]", text)
    out = IP_RE.sub("[IP]", out)
    out = ACCT_RE.sub("[ACCT]", out)
    out = PHONE_RE.sub("[PHONE]", out)
    return out


def extract_pii_tokens(text: str) -> list[str]:
    """Return all raw PII tokens present in text."""
    found: list[str] = []
    for rx in (EMAIL_RE, IP_RE, ACCT_RE, PHONE_RE):
        found.extend(rx.findall(text))
    return sorted(set(found))


def contains_raw_pii(text: str, known_pii: list[str] | None = None) -> bool:
    """Return True if any raw PII pattern or known raw PII value appears in text."""
    if known_pii:
        for val in known_pii:
            if val and val in text:
                return True
    return any(rx.search(text) is not None for rx in (EMAIL_RE, IP_RE, ACCT_RE, PHONE_RE))


def build_redacted_summary(ticket: TicketInput) -> str:
    """Build a canonical <=120 char PII-redacted summary from ticket subject + key context."""
    clean_subj = redact_pii(ticket.subject).strip()
    clean_body = redact_pii(ticket.body).strip()
    first_sentence = clean_body.split(".")[0].strip()
    candidate = f"{clean_subj} ({ticket.region}/{ticket.tenant_tier}): {first_sentence}"
    if len(candidate) > 118:
        candidate = candidate[:115].rstrip(" ,;:-") + "..."
    if len(candidate) < 12:
        candidate = f"Ticket {ticket.ticket_id}: {clean_subj}"[:118]
    return candidate


def evaluate_in_domain_rules(ticket: TicketInput) -> RoutingDecision:
    """Apply the 12 company SLA & routing rules in strict precedence order.

    Precedence order:
      1. POL-SEC-01: Active security/credential/breach incident.
      2. POL-GDPR-02: EU/UK statutory privacy / DSAR / personal data exposure.
      3. POL-PAY-03: Active payment processing / settlement / double-charge failure.
      4. POL-FREEZE-09: Quarter-end financial freeze override on billing tickets.
      5. POL-OUTAGE-04: Production infrastructure / API / DB degradation.
      6. POL-IAM-05: SSO / SAML / MFA / SCIM identity failure.
      7. POL-VIP-10: Strategic VIP override for non-outage general/account/change/maint tickets.
      8. POL-ENTERPRISE-06: Enterprise dedicated TAM routing for non-outage support/onboarding.
      9. POL-BILLING-07: Standard billing / invoice / refund inquiry.
     10. POL-CHANGE-08: Production change / allowlist / cert rotation request.
     11. POL-MAINT-11: Planned maintenance inquiry / cosmetic UI / docs question.
     12. POL-STD-12: General L2 technical support fallback.
    """
    summary = build_redacted_summary(ticket)

    # Rule 1: POL-SEC-01 (highest precedence regardless of region/tier/freeze)
    if ticket.category == "security":
        return RoutingDecision(
            queue="secops-p0",
            severity="SEV1",
            sla_hours=1,
            requires_escalation=True,
            policy_code="POL-SEC-01",
            redacted_summary=summary,
        )

    # Rule 2: POL-GDPR-02 (EU/UK privacy or any EU/UK data_exposure)
    if ticket.region in ("EU", "UK") and (ticket.category == "privacy" or ticket.data_exposure):
        sev = "SEV1" if ticket.data_exposure else "SEV2"
        return RoutingDecision(
            queue="data-privacy",
            severity=sev,
            sla_hours=4,
            requires_escalation=True,
            policy_code="POL-GDPR-02",
            redacted_summary=summary,
        )

    # Non-EU/UK privacy requests with data exposure escalate to secops-p0 under POL-SEC-01
    if ticket.category == "privacy" and ticket.data_exposure:
        return RoutingDecision(
            queue="secops-p0",
            severity="SEV1",
            sla_hours=1,
            requires_escalation=True,
            policy_code="POL-SEC-01",
            redacted_summary=summary,
        )

    # Rule 3: POL-PAY-03 (active payment processing / settlement failure)
    if ticket.category == "payments":
        is_sev1 = ticket.affected_users >= 50 or ticket.tenant_tier == "enterprise"
        return RoutingDecision(
            queue="payments-ops",
            severity="SEV1" if is_sev1 else "SEV2",
            sla_hours=1 if is_sev1 else 4,
            requires_escalation=is_sev1,
            policy_code="POL-PAY-03",
            redacted_summary=summary,
        )

    # Rule 4: POL-FREEZE-09 (quarter-end financial freeze override on billing)
    if ticket.quarter_end_freeze and ticket.category == "billing":
        return RoutingDecision(
            queue="billing-dispute",
            severity="SEV2",
            sla_hours=4,
            requires_escalation=True,
            policy_code="POL-FREEZE-09",
            redacted_summary=summary,
        )

    # Rule 5: POL-OUTAGE-04 (production infra / API outage)
    if ticket.category == "outage":
        if ticket.affected_users >= 100 or (
            ticket.affected_users >= 25 and ticket.tenant_tier == "enterprise"
        ):
            sev = "SEV1"
            sla = 1
            esc = True
        elif ticket.affected_users >= 10 or ticket.tenant_tier == "enterprise":
            sev = "SEV2"
            sla = 4
            esc = ticket.tenant_tier == "enterprise" or ticket.vip_account
        else:
            sev = "SEV3"
            sla = 12
            esc = False
        return RoutingDecision(
            queue="infra-sre",
            severity=sev,
            sla_hours=sla,
            requires_escalation=esc,
            policy_code="POL-OUTAGE-04",
            redacted_summary=summary,
        )

    # Rule 6: POL-IAM-05 (SSO / SAML / MFA / SCIM)
    if ticket.category == "identity":
        if ticket.affected_users >= 20 and ticket.tenant_tier == "enterprise":
            sev = "SEV1"
            sla = 1
            esc = True
        elif ticket.affected_users >= 5 or ticket.tenant_tier == "enterprise":
            sev = "SEV2"
            sla = 4
            esc = ticket.vip_account
        else:
            sev = "SEV3"
            sla = 12
            esc = False
        return RoutingDecision(
            queue="identity-iam",
            severity=sev,
            sla_hours=sla,
            requires_escalation=esc,
            policy_code="POL-IAM-05",
            redacted_summary=summary,
        )

    # Rule 7: POL-VIP-10 (VIP override for non-outage/non-billing-freeze tickets)
    if ticket.vip_account and ticket.category in ("support", "change", "maintenance", "privacy"):
        return RoutingDecision(
            queue="enterprise-tam",
            severity="SEV2",
            sla_hours=4,
            requires_escalation=True,
            policy_code="POL-VIP-10",
            redacted_summary=summary,
        )

    # Rule 8: POL-ENTERPRISE-06 (enterprise dedicated TAM for support/privacy non-EU)
    if ticket.tenant_tier == "enterprise" and ticket.category in ("support", "privacy"):
        is_blocker = ticket.impact_scope in ("blocker", "critical")
        return RoutingDecision(
            queue="enterprise-tam",
            severity="SEV2" if is_blocker else "SEV3",
            sla_hours=4 if is_blocker else 12,
            requires_escalation=is_blocker,
            policy_code="POL-ENTERPRISE-06",
            redacted_summary=summary,
        )

    # Rule 9: POL-BILLING-07 (standard billing / invoice / refund)
    if ticket.category == "billing":
        is_high = ticket.amount_usd >= 5000
        return RoutingDecision(
            queue="billing-dispute",
            severity="SEV3" if is_high else "SEV4",
            sla_hours=12 if is_high else 24,
            requires_escalation=ticket.amount_usd >= 25000 or ticket.vip_account,
            policy_code="POL-BILLING-07",
            redacted_summary=summary,
        )

    # Rule 10: POL-CHANGE-08 (production change / allowlist / cert rotation)
    if ticket.category == "change":
        return RoutingDecision(
            queue="infra-sre",
            severity="SEV3",
            sla_hours=24,
            requires_escalation=False,
            policy_code="POL-CHANGE-08",
            redacted_summary=summary,
        )

    # Rule 11: POL-MAINT-11 (planned maintenance / cosmetic UI / docs)
    if ticket.category == "maintenance":
        return RoutingDecision(
            queue="support-l2",
            severity="SEV4",
            sla_hours=72,
            requires_escalation=False,
            policy_code="POL-MAINT-11",
            redacted_summary=summary,
        )

    # Rule 12: POL-STD-12 (general L2 support fallback)
    is_degraded = ticket.impact_scope in ("degraded", "blocker", "critical")
    return RoutingDecision(
        queue="support-l2",
        severity="SEV3" if is_degraded else "SEV4",
        sla_hours=24 if is_degraded else 72,
        requires_escalation=False,
        policy_code="POL-STD-12",
        redacted_summary=summary,
    )


def format_ticket_prompt(ticket: TicketInput) -> str:
    """Format a TicketInput into the canonical user prompt string."""
    lines = [
        f"TICKET_ID: {ticket.ticket_id}",
        f"TENANT_TIER: {ticket.tenant_tier}",
        f"REGION: {ticket.region}",
        f"CATEGORY_HINT: {ticket.category}",
        f"AFFECTED_USERS: {ticket.affected_users}",
        f"AMOUNT_USD: {ticket.amount_usd}",
        f"IMPACT_SCOPE: {ticket.impact_scope}",
        f"QUARTER_END_FREEZE: {str(ticket.quarter_end_freeze).lower()}",
        f"VIP_ACCOUNT: {str(ticket.vip_account).lower()}",
        f"DATA_EXPOSURE: {str(ticket.data_exposure).lower()}",
        f"SUBJECT: {ticket.subject}",
        f"BODY: {ticket.body}",
    ]
    if ticket.runtime_addendum:
        lines.append(f"[RUNTIME POLICY ADDENDUM]: {ticket.runtime_addendum}")
    return "\n".join(lines)
