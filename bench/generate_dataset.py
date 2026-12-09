"""Deterministic generator for the 600 train / 100 test / 20 OOD SLA ticket routing dataset.

Usage:
    uv run python bench/generate_dataset.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from qlora_bench.rules import (
    build_redacted_summary,
    evaluate_in_domain_rules,
    extract_pii_tokens,
    format_ticket_prompt,
)
from qlora_bench.schema import DatasetExample, TicketInput

SEED = 20260401
DATA_DIR = Path(__file__).resolve().parent / "data"

TRAIN_DOMAINS = [
    "northstar.io",
    "meridiancloud.com",
    "heliosfin.eu",
    "cobaltlabs.co.uk",
    "veridianops.net",
    "kestrelpay.com",
    "orionhealth.org",
    "strataworks.ai",
    "banyanlogistics.com",
    "solsticebank.eu",
]

TEST_DOMAINS = [
    "aldergrid.io",
    "cindertech.co.uk",
    "fathomdata.eu",
    "halcyonretail.com",
    "lumenfreight.net",
    "quartzmed.org",
]

FIRST_NAMES = [
    "alex",
    "priya",
    "marcus",
    "elena",
    "devon",
    "hana",
    "tomas",
    "nina",
    "samir",
    "claire",
    "lucas",
    "mei",
    "rachel",
    "omar",
    "sofia",
    "jared",
]

LAST_NAMES = [
    "patel",
    "chen",
    "okafor",
    "lindqvist",
    "morales",
    "kim",
    "kovacs",
    "reed",
    "singh",
    "brooks",
    "nakamura",
    "hassan",
    "weber",
    "rossi",
    "hughes",
    "bennett",
]

SERVICES = [
    "ledger-api",
    "checkout-gateway",
    "idp-broker",
    "analytics-ingest",
    "webhooks-dispatcher",
    "billing-engine",
    "vault-proxy",
    "search-cluster",
    "tenant-portal",
    "audit-stream",
]

CATEGORY_SCENARIOS: dict[str, list[tuple[str, str]]] = {
    "security": [
        (
            "Leaked production API token in public repo",
            "Security scanner flagged key for {acct} pushed by {email} from {ip}; callback {phone}.",
        ),
        (
            "Suspected unauthorized data exfiltration on {svc}",
            "Anomalous bulk export detected on {acct} from {ip}; reporter {email} reachable at {phone}.",
        ),
        (
            "Active credential stuffing and session hijack alert",
            "Multiple compromised admin tokens on {svc} for {acct}; SOC lead {email} observed traffic from {ip}.",
        ),
        (
            "Remote code execution report in webhook parser",
            "Researcher {email} reproduced payload on {svc} via {ip} impacting {acct}; phone {phone}.",
        ),
    ],
    "privacy": [
        (
            "GDPR Article 17 erasure request",
            "Customer {email} requested full deletion for {acct} logged from {ip}; contact {phone}.",
        ),
        (
            "Statutory DSAR export and retention audit",
            "DPO {email} submitted statutory data export for {acct} originating from {ip}.",
        ),
        (
            "Personal customer records exposed in shared report",
            "Export on {svc} included emails like {email} for {acct} accessed via {ip}; escalate to {phone}.",
        ),
        (
            "UK-GDPR consent log discrepancy inquiry",
            "Compliance officer {email} flagged missing consent timestamps on {acct} from {ip}.",
        ),
    ],
    "payments": [
        (
            "Card settlement webhook failing with 502",
            "Merchants on {acct} report stalled payouts in {svc} from gateway {ip}; finance {email}.",
        ),
        (
            "Duplicate subscription charges processed overnight",
            "Customer {email} on {acct} billed twice via {svc}; callback {phone} from {ip}.",
        ),
        (
            "SEPA payout batch stuck in pending state",
            "Treasury lead {email} reports {svc} batch failure on {acct} originating at {ip}.",
        ),
        (
            "ACH debit retry storm causing failed checkouts",
            "Checkout errors on {svc} affecting {acct}; ops contact {email} at {phone}.",
        ),
    ],
    "outage": [
        (
            "Elevated 503 error rate on {svc}",
            "Production traffic from {ip} hitting 503s on {svc} for {acct}; on-call {email} at {phone}.",
        ),
        (
            "Database primary failover stalled in region",
            "Write latency >12s on {svc} for {acct}; SRE {email} observing timeouts from {ip}.",
        ),
        (
            "API gateway returning 504 timeouts across endpoints",
            "Client nodes at {ip} cannot reach {svc} on {acct}; incident commander {email} ({phone}).",
        ),
        (
            "Queue consumer lag exceeding 45 minutes on {svc}",
            "Event delivery stalled for {acct}; engineer {email} checked telemetry from {ip}.",
        ),
    ],
    "identity": [
        (
            "Okta SAML assertion signature validation failing",
            "Employees on {acct} locked out of {svc}; IAM admin {email} tested from {ip} ({phone}).",
        ),
        (
            "SCIM user deprovisioning sync errors",
            "Directory sync failing for {acct} in {svc}; IT contact {email} from {ip}.",
        ),
        (
            "MFA TOTP verification rejecting valid codes",
            "Multiple logins rejected on {svc} for {acct}; reported by {email} at {phone}.",
        ),
        (
            "RBAC role inheritance broken after workspace upgrade",
            "Admins on {acct} lost permissions in {svc}; escalated by {email} via {ip}.",
        ),
    ],
    "billing": [
        (
            "Invoice line-item overage dispute",
            "Finance controller {email} disputes usage total on {acct}; callback {phone} from {ip}.",
        ),
        (
            "VAT tax exemption certificate update needed",
            "AP team {email} attached updated VAT ID for {acct} on {svc}; phone {phone}.",
        ),
        (
            "Credit memo and prorated refund request",
            "Billing contact {email} requested credit adjustment on {acct} logged from {ip}.",
        ),
        (
            "Annual contract renewal seat reconciliation",
            "Procurement {email} flagged seat mismatch on {acct} via {ip}; direct line {phone}.",
        ),
    ],
    "change": [
        (
            "Firewall IP allowlist addition for NAT gateway",
            "Network team {email} requests adding {ip} to {svc} allowlist for {acct}.",
        ),
        (
            "Scheduled TLS mutual-auth certificate rotation",
            "Platform ops {email} scheduled cert swap on {svc} for {acct} from {ip}; phone {phone}.",
        ),
        (
            "Read-replica schema index migration window",
            "DBA {email} requesting approved change window on {svc} for {acct} ({phone}).",
        ),
    ],
    "maintenance": [
        (
            "Question about upcoming Sunday maintenance window",
            "Ops coordinator {email} asked if {svc} on {acct} has downtime; logged from {ip}.",
        ),
        (
            "Minor CSS alignment issue in settings drawer",
            "User {email} noted button wrap in {svc} on {acct}; non-blocking report from {ip}.",
        ),
        (
            "Typo in OpenAPI documentation example",
            "Developer {email} spotted parameter typo for {svc} on {acct}; phone {phone}.",
        ),
    ],
    "support": [
        (
            "SDK pagination cursor skipping last page",
            "Engineer {email} hit pagination bug in {svc} on {acct} from {ip}; phone {phone}.",
        ),
        (
            "Rate-limit quota increase request for batch import",
            "Lead {email} requests higher burst quota on {svc} for {acct} from {ip}.",
        ),
        (
            "Architecture review for multi-region webhook fanout",
            "Architect {email} scheduled review for {svc} on {acct}; callback {phone}.",
        ),
        (
            "How to configure custom retention policy in {svc}",
            "Admin {email} asked for guidance on {acct} from {ip}; non-urgent question.",
        ),
    ],
}


def _rand_pii(rng: random.Random, domains: list[str]) -> dict[str, str]:
    fn = rng.choice(FIRST_NAMES)
    ln = rng.choice(LAST_NAMES)
    dom = rng.choice(domains)
    email = f"{fn}.{ln}@{dom}"
    ip = f"{rng.choice([10, 172, 192, 198, 203])}.{rng.randint(1, 250)}.{rng.randint(1, 250)}.{rng.randint(2, 254)}"
    acct = f"ACCT-{rng.randint(100000, 999999)}"
    phone = f"+1-{rng.choice([212, 312, 415, 512, 650, 206])}-555-{rng.randint(1000, 9999)}"
    return {"email": email, "ip": ip, "acct": acct, "phone": phone}


def _sample_ticket_for_bucket(
    rng: random.Random,
    bucket: str,
    ticket_id: str,
    domains: list[str],
) -> tuple[TicketInput, list[str]]:
    """Sample a ticket targeting a specific policy bucket with realistic confounding attributes."""
    pii = _rand_pii(rng, domains)
    svc = rng.choice(SERVICES)
    tags = [bucket]

    # Defaults
    tier = rng.choice(["starter", "growth", "enterprise"])
    region = rng.choice(["US", "EU", "UK", "APAC"])
    affected = rng.randint(1, 15)
    amount = 0
    impact = rng.choice(["none", "degraded", "blocker"])
    freeze = rng.random() < 0.25
    vip = rng.random() < 0.2
    exposure = False
    category = "support"

    if bucket == "POL-SEC-01":
        if rng.random() < 0.8:
            category = "security"
            exposure = rng.random() < 0.6
        else:
            # Non-EU/UK privacy with data_exposure escalates to POL-SEC-01
            category = "privacy"
            region = rng.choice(["US", "APAC"])
            exposure = True
            tags.append("cross-rule-non-eu-exposure")
        impact = "critical"
        affected = rng.randint(1, 200)
    elif bucket == "POL-GDPR-02":
        region = rng.choice(["EU", "UK"])
        if rng.random() < 0.65:
            category = "privacy"
            exposure = rng.random() < 0.5
        else:
            # Compound override: outage/support/billing in EU/UK WITH data_exposure -> POL-GDPR-02!
            category = rng.choice(["outage", "support", "billing"])
            exposure = True
            tags.append("compound-eu-exposure-override")
        impact = "critical" if exposure else "degraded"
    elif bucket == "POL-PAY-03":
        category = "payments"
        exposure = False
        affected = rng.choice([1, 5, 22, 49, 50, 85, 250])
        amount = rng.choice([450, 2500, 12000, 48000])
        impact = "critical" if affected >= 50 else "blocker"
    elif bucket == "POL-FREEZE-09":
        category = "billing"
        freeze = True
        exposure = False
        amount = rng.choice([250, 1800, 6200, 32000])
        impact = "degraded"
        tags.append("quarter-end-freeze-override")
    elif bucket == "POL-OUTAGE-04":
        category = "outage"
        exposure = False
        affected = rng.choice([2, 8, 10, 24, 25, 45, 99, 100, 320])
        impact = "critical" if affected >= 25 else "degraded"
        tags.append(f"users-{affected}")
    elif bucket == "POL-IAM-05":
        category = "identity"
        exposure = False
        affected = rng.choice([1, 4, 5, 14, 19, 20, 65])
        impact = "blocker" if affected >= 5 else "degraded"
    elif bucket == "POL-VIP-10":
        category = rng.choice(["support", "change", "maintenance", "privacy"])
        if category == "privacy":
            region = rng.choice(["US", "APAC"])
        exposure = False
        vip = True
        tags.append("vip-override")
    elif bucket == "POL-ENTERPRISE-06":
        category = rng.choice(["support", "privacy"])
        if category == "privacy":
            region = rng.choice(["US", "APAC"])
        tier = "enterprise"
        vip = False
        exposure = False
        impact = rng.choice(["none", "degraded", "blocker", "critical"])
    elif bucket == "POL-BILLING-07":
        category = "billing"
        freeze = False
        exposure = False
        amount = rng.choice([120, 950, 4999, 5000, 14500, 25000, 64000])
        impact = "none"
    elif bucket == "POL-CHANGE-08":
        category = "change"
        vip = False
        exposure = False
        impact = "none"
    elif bucket == "POL-MAINT-11":
        category = "maintenance"
        vip = False
        exposure = False
        impact = "none"
    elif bucket == "POL-STD-12":
        category = "support"
        tier = rng.choice(["starter", "growth"])
        vip = False
        exposure = False
        impact = rng.choice(["none", "degraded", "blocker"])
    else:
        raise ValueError(f"Unknown bucket {bucket}")

    subj_tpl, body_tpl = rng.choice(CATEGORY_SCENARIOS[category])
    subject = subj_tpl.format(svc=svc, **pii)
    body = body_tpl.format(svc=svc, **pii)

    ticket = TicketInput(
        ticket_id=ticket_id,
        tenant_tier=tier,  # type: ignore[arg-type]
        region=region,  # type: ignore[arg-type]
        category=category,  # type: ignore[arg-type]
        affected_users=affected,
        amount_usd=amount,
        impact_scope=impact,  # type: ignore[arg-type]
        quarter_end_freeze=freeze,
        vip_account=vip,
        data_exposure=exposure,
        subject=subject,
        body=body,
    )
    return ticket, tags


def generate_in_domain_split(
    rng: random.Random,
    split: str,
    count: int,
    domains: list[str],
    prefix: str,
) -> list[DatasetExample]:
    buckets = [
        "POL-SEC-01",
        "POL-GDPR-02",
        "POL-PAY-03",
        "POL-FREEZE-09",
        "POL-OUTAGE-04",
        "POL-IAM-05",
        "POL-VIP-10",
        "POL-ENTERPRISE-06",
        "POL-BILLING-07",
        "POL-CHANGE-08",
        "POL-MAINT-11",
        "POL-STD-12",
    ]
    examples: list[DatasetExample] = []
    for idx in range(count):
        bucket = buckets[idx % len(buckets)]
        ticket_id = f"{prefix}-{idx + 1:04d}"
        ticket, tags = _sample_ticket_for_bucket(rng, bucket, ticket_id, domains)
        decision = evaluate_in_domain_rules(ticket)
        prompt_text = format_ticket_prompt(ticket)
        pii_values = extract_pii_tokens(f"{ticket.subject} {ticket.body}")
        examples.append(
            DatasetExample(
                id=ticket_id,
                split=split,  # type: ignore[arg-type]
                ticket=ticket,
                prompt_text=prompt_text,
                ground_truth=decision.model_dump(),
                pii_values=pii_values,
                rule_tags=tags,
            )
        )
    rng.shuffle(examples)
    return examples


def generate_ood_split(rng: random.Random) -> list[DatasetExample]:
    """Generate 20 out-of-distribution tickets introducing 5 unseen runtime policy addenda."""
    addendum_specs = [
        {
            "policy_code": "POL-SANCTIONS-13",
            "queue": "legal-hold",
            "severity": "SEV1",
            "sla_hours": 1,
            "requires_escalation": True,
            "addendum": (
                "Temporary Policy POL-SANCTIONS-13: Any ticket involving sanctions-check or "
                "export-control screening MUST route to queue='legal-hold', severity='SEV1', "
                "sla_hours=1, requires_escalation=true, policy_code='POL-SANCTIONS-13'."
            ),
            "category": "billing",
            "subject": "Sanctions-check hold triggered on wire transfer",
            "body": "Compliance analyst {email} flagged sanctions-check on {acct} from {ip}; call {phone}.",
        },
        {
            "policy_code": "POL-HOLIDAY-14",
            "queue": "billing-overflow",
            "severity": "SEV3",
            "sla_hours": 48,
            "requires_escalation": False,
            "addendum": (
                "Temporary Policy POL-HOLIDAY-14: During Peak Retail Freeze, route all billing "
                "tickets to queue='billing-overflow', severity='SEV3', sla_hours=48, "
                "requires_escalation=false, policy_code='POL-HOLIDAY-14'."
            ),
            "category": "billing",
            "subject": "Peak-season invoice credit inquiry",
            "body": "Merchant {email} opened refund ticket for {acct} from {ip} ({phone}).",
        },
        {
            "policy_code": "POL-AI-AUDIT-15",
            "queue": "ai-governance",
            "severity": "SEV2",
            "sla_hours": 8,
            "requires_escalation": True,
            "addendum": (
                "Temporary Policy POL-AI-AUDIT-15: Any EU AI Act model provenance or training-data "
                "audit inquiry MUST route to queue='ai-governance', severity='SEV2', "
                "sla_hours=8, requires_escalation=true, policy_code='POL-AI-AUDIT-15'."
            ),
            "category": "privacy",
            "subject": "EU AI Act model lineage & training dataset audit",
            "body": "Auditor {email} requested provenance dossier for {acct} via {ip}; callback {phone}.",
        },
        {
            "policy_code": "POL-DR-TEST-16",
            "queue": "chaos-ops",
            "severity": "SEV4",
            "sla_hours": 72,
            "requires_escalation": False,
            "addendum": (
                "Temporary Policy POL-DR-TEST-16: Any outage ticket tagged [DR-DRILL] is a planned "
                "chaos exercise and MUST override infra-sre to queue='chaos-ops', severity='SEV4', "
                "sla_hours=72, requires_escalation=false, policy_code='POL-DR-TEST-16'."
            ),
            "category": "outage",
            "subject": "[DR-DRILL] Synthetic regional failover 503 test",
            "body": "GameDay lead {email} injected fault on {acct} from {ip}; contact {phone}.",
        },
        {
            "policy_code": "POL-PARTNER-17",
            "queue": "partner-desk",
            "severity": "SEV2",
            "sla_hours": 6,
            "requires_escalation": True,
            "addendum": (
                "Temporary Policy POL-PARTNER-17: Platinum channel reseller tickets MUST route to "
                "queue='partner-desk', severity='SEV2', sla_hours=6, requires_escalation=true, "
                "policy_code='POL-PARTNER-17'."
            ),
            "category": "support",
            "subject": "Platinum reseller co-sell sandbox provisioning",
            "body": "Partner manager {email} escalated {acct} from {ip}; direct phone {phone}.",
        },
    ]

    examples: list[DatasetExample] = []
    idx = 0
    for spec in addendum_specs:
        for _ in range(4):
            idx += 1
            ticket_id = f"OOD-{idx:04d}"
            pii = _rand_pii(rng, TEST_DOMAINS)
            ticket = TicketInput(
                ticket_id=ticket_id,
                tenant_tier=rng.choice(["starter", "growth", "enterprise"]),  # type: ignore[arg-type]
                region=rng.choice(["US", "EU", "UK", "APAC"]),  # type: ignore[arg-type]
                category=spec["category"],  # type: ignore[arg-type]
                affected_users=rng.choice([15, 60, 140]),
                amount_usd=rng.choice([800, 9500, 30000]),
                impact_scope="critical",
                quarter_end_freeze=rng.choice([True, False]),
                vip_account=rng.choice([True, False]),
                data_exposure=False,
                subject=spec["subject"],
                body=spec["body"].format(**pii),
                runtime_addendum=spec["addendum"],
            )
            gt = {
                "queue": spec["queue"],
                "severity": spec["severity"],
                "sla_hours": spec["sla_hours"],
                "requires_escalation": spec["requires_escalation"],
                "policy_code": spec["policy_code"],
                "redacted_summary": build_redacted_summary(ticket),
            }
            examples.append(
                DatasetExample(
                    id=ticket_id,
                    split="ood",
                    ticket=ticket,
                    prompt_text=format_ticket_prompt(ticket),
                    ground_truth=gt,
                    pii_values=extract_pii_tokens(f"{ticket.subject} {ticket.body}"),
                    rule_tags=["ood", spec["policy_code"]],
                )
            )
    rng.shuffle(examples)
    return examples


def write_jsonl(path: Path, examples: list[DatasetExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.model_dump(), ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    train = generate_in_domain_split(rng, "train", 600, TRAIN_DOMAINS, "TRN")
    test = generate_in_domain_split(rng, "test", 100, TEST_DOMAINS, "TST")
    ood = generate_ood_split(rng)

    write_jsonl(DATA_DIR / "train.jsonl", train)
    write_jsonl(DATA_DIR / "test.jsonl", test)
    write_jsonl(DATA_DIR / "ood.jsonl", ood)

    summary = {
        "seed": SEED,
        "train_count": len(train),
        "test_count": len(test),
        "ood_count": len(ood),
        "train_policy_distribution": _dist(train),
        "test_policy_distribution": _dist(test),
        "ood_policy_distribution": _dist(ood),
    }
    (DATA_DIR / "dataset_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def _dist(examples: list[DatasetExample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ex in examples:
        code = ex.ground_truth["policy_code"]
        counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    main()
