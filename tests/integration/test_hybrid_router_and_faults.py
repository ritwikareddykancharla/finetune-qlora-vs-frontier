"""Integration & fault-injection tests for HybridTicketRouter, baseline, and FastAPI server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qlora_bench.baseline.prompted_router import NaivePromptedRouter
from qlora_bench.clients import FaultInjectingClient, ModelCallResult
from qlora_bench.hybrid_router import HybridTicketRouter
from qlora_bench.rules import evaluate_in_domain_rules
from qlora_bench.schema import TicketInput
from qlora_bench.server import create_app


class StubModelClient:
    """Deterministic test double implementing RouterModelClient without external network."""

    def __init__(self, model_key: str, ood_aware: bool = False, fail_all: bool = False) -> None:
        self.model_key = model_key
        self.ood_aware = ood_aware
        self.fail_all = fail_all
        self.calls = 0

    def generate(self, ticket: TicketInput) -> ModelCallResult:
        self.calls += 1
        if self.fail_all:
            return ModelCallResult(
                model_key=self.model_key,
                raw_output="",
                latency_ms=50.0,
                prompt_tokens=100,
                completion_tokens=0,
                cost_usd=0.0,
                error="simulated_upstream_503",
            )
        if ticket.runtime_addendum and self.ood_aware:
            payload = {
                "queue": "legal-hold",
                "severity": "SEV1",
                "sla_hours": 1,
                "requires_escalation": True,
                "policy_code": "POL-SANCTIONS-13",
                "redacted_summary": "Sanctions hold applied via runtime addendum on [ACCT]",
            }
        else:
            payload = evaluate_in_domain_rules(ticket).model_dump()
        return ModelCallResult(
            model_key=self.model_key,
            raw_output=json.dumps(payload),
            latency_ms=110.0 if not self.ood_aware else 950.0,
            prompt_tokens=160 if not self.ood_aware else 1800,
            completion_tokens=65,
            cost_usd=0.00003 if not self.ood_aware else 0.00068,
        )


def _sample_in_domain_ticket() -> TicketInput:
    return TicketInput(
        ticket_id="INT-001",
        tenant_tier="enterprise",
        region="EU",
        category="outage",
        affected_users=40,
        impact_scope="critical",
        data_exposure=True,
        subject="EU API 500 leaking user emails",
        body="On-call jane.doe@aldergrid.io saw leaks on ACCT-554433 from 203.0.113.19.",
    )


def _sample_ood_ticket() -> TicketInput:
    return TicketInput(
        ticket_id="INT-OOD-001",
        tenant_tier="growth",
        region="US",
        category="billing",
        affected_users=1,
        amount_usd=15000,
        subject="Sanctions-check wire freeze",
        body="Analyst omar.singh@aldergrid.io flagged ACCT-889900 from 198.51.100.5.",
        runtime_addendum="POL-SANCTIONS-13: route to legal-hold, SEV1, sla_hours=1, requires_escalation=true.",
    )


def test_hybrid_router_uses_qlora_fast_path_for_in_domain() -> None:
    q = StubModelClient("qlora_qwen25_1.5b", ood_aware=False)
    f = StubModelClient("frontier_qwen25_72b", ood_aware=True)
    router = HybridTicketRouter(qlora_client=q, frontier_client=f)

    res = router.route(_sample_in_domain_ticket())
    assert res.status == "routed_qlora"
    assert res.fallback_triggered is False
    assert q.calls == 1
    assert f.calls == 0
    assert res.decision is not None
    assert res.decision["policy_code"] == "POL-GDPR-02"


def test_hybrid_router_bypasses_qlora_on_ood_addendum() -> None:
    q = StubModelClient("qlora_qwen25_1.5b", ood_aware=False)
    f = StubModelClient("frontier_qwen25_72b", ood_aware=True)
    router = HybridTicketRouter(qlora_client=q, frontier_client=f)

    res = router.route(_sample_ood_ticket())
    assert res.status == "routed_frontier_ood"
    assert res.fallback_triggered is True
    assert res.fallback_reason == "ood_runtime_addendum"
    assert q.calls == 0
    assert f.calls == 1
    assert res.decision is not None
    assert res.decision["queue"] == "legal-hold"
    assert res.decision["policy_code"] == "POL-SANCTIONS-13"


@pytest.mark.parametrize(
    "fault_mode",
    ["malformed_json", "markdown_fence", "pii_leak", "timeout", "invalid_enum"],
)
def test_hybrid_recovers_from_all_injected_faults_while_baseline_fails(fault_mode: str) -> None:
    ticket = _sample_in_domain_ticket()
    q_faulty = FaultInjectingClient(StubModelClient("qlora_qwen25_1.5b"), fault_mode=fault_mode)
    f_ok = StubModelClient("frontier_qwen25_72b", ood_aware=True)

    # Baseline naive router has no guard or fallback
    naive = NaivePromptedRouter(q_faulty)
    base_res = naive.route(ticket)
    if fault_mode in ("malformed_json", "markdown_fence", "timeout"):
        assert base_res.parse_error is not None
    elif fault_mode == "pii_leak":
        # Naive baseline blindly accepts leaked raw email/ACCT!
        assert base_res.parsed_decision is not None
        assert "jane.doe@aldergrid.io" in base_res.parsed_decision["redacted_summary"]

    # Hybrid router catches every single fault and recovers via Frontier
    hybrid = HybridTicketRouter(qlora_client=q_faulty, frontier_client=f_ok)
    h_res = hybrid.route(ticket)
    assert h_res.status == "routed_frontier_fallback"
    assert h_res.fallback_triggered is True
    assert h_res.decision is not None
    assert h_res.decision["policy_code"] == "POL-GDPR-02"
    assert "jane.doe@aldergrid.io" not in h_res.decision["redacted_summary"]
    assert len(h_res.trace) == 2


def test_double_failure_returns_rejected_with_no_corrupt_decision() -> None:
    q_down = StubModelClient("qlora_qwen25_1.5b", fail_all=True)
    f_down = StubModelClient("frontier_qwen25_72b", fail_all=True)
    router = HybridTicketRouter(qlora_client=q_down, frontier_client=f_down)

    res = router.route(_sample_in_domain_ticket())
    assert res.status == "rejected"
    assert res.decision is None
    assert res.fallback_triggered is True


def test_fastapi_endpoints_offline(tmp_path: Path) -> None:
    # Works cleanly even on an empty results dir without GPU/HF_TOKEN
    app = create_app(results_dir=tmp_path, ui_dir=tmp_path / "missing_ui")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_res = client.get("/api/results")
    assert r_res.status_code == 200

    # Test POST /api/route normal + fault-injected fallback
    ticket_payload = _sample_in_domain_ticket().model_dump()
    r_route = client.post("/api/route", json={"ticket": ticket_payload})
    assert r_route.status_code == 200
    body = r_route.json()
    assert body["status"] == "routed_qlora"
    assert body["decision"]["policy_code"] == "POL-GDPR-02"

    r_fault = client.post("/api/route", json={"ticket": ticket_payload, "inject_fault": "pii_leak"})
    assert r_fault.status_code == 200
    f_body = r_fault.json()
    assert f_body["status"] == "routed_frontier_fallback"
    assert f_body["fallback_triggered"] is True
    assert "pii_leak_detected" in (f_body["fallback_reason"] or "")


def test_fastapi_serves_real_recorded_benchmark_and_ui() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    app = create_app(results_dir=repo_root / "bench" / "results", ui_dir=repo_root / "ui")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["results_loaded"] is True
    assert "qlora_qwen25_1.5b" in h["models_available"]
    assert "frontier_qwen25_72b" in h["models_available"]

    r_res = client.get("/api/results")
    assert r_res.status_code == 200
    res = r_res.json()
    assert res["models"]["qlora_qwen25_1.5b"]["in_domain"]["count"] == 100
    assert res["models"]["qlora_qwen25_1.5b"]["ood"]["count"] == 20
    assert res["models"]["hybrid_qlora_plus_frontier"]["ood"]["exact_match_rate"] == 1.0

    r_pred = client.get("/api/predictions?model=qlora_qwen25_1.5b&split=test&limit=10")
    assert r_pred.status_code == 200
    assert r_pred.json()["count"] == 10

    r_diff = client.get("/api/diff/OOD-0001")
    assert r_diff.status_code == 200
    assert "qlora_qwen25_1.5b" in r_diff.json()["models"]

    r_svg = client.get("/api/architecture.svg")
    assert r_svg.status_code == 200
    assert "image/svg+xml" in r_svg.headers["content-type"]

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Fine-Tuned Small Model vs. Prompted Frontier Models" in r_ui.text
    assert "./architecture.svg" in r_ui.text
    assert "/api/architecture.svg" not in r_ui.text

    r_static_svg = client.get("/architecture.svg")
    assert r_static_svg.status_code == 200
    assert "image/svg+xml" in r_static_svg.headers["content-type"]

    r_static_res = client.get("/data/results.json")
    assert r_static_res.status_code == 200
    assert r_static_res.json()["models"]["qlora_qwen25_1.5b"]["in_domain"]["count"] == 100
