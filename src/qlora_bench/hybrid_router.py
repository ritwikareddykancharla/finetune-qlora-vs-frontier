"""Production hybrid router: QLoRA 1.5B fast-path + OOD/validation fallback to Frontier 72B."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from qlora_bench.clients import ModelCallResult, RouterModelClient
from qlora_bench.schema import TicketInput
from qlora_bench.validator import RoutingValidator, is_ood_ticket


@dataclass(slots=True)
class RouteTraceStep:
    """Audit log entry for one stage in the hybrid routing pipeline."""

    stage: str
    model_key: str | None
    outcome: str
    latency_ms: float
    cost_usd: float
    detail: str | None = None


@dataclass(slots=True)
class HybridRouteResult:
    """Full decision + telemetry + audit trace for a routed ticket."""

    ticket_id: str
    status: str  # "routed_qlora" | "routed_frontier_ood" | "routed_frontier_fallback" | "rejected"
    model_used: str
    decision: dict[str, Any] | None
    raw_output: str
    total_latency_ms: float
    total_cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    fallback_triggered: bool
    fallback_reason: str | None
    trace: list[RouteTraceStep] = field(default_factory=list)


class HybridTicketRouter:
    """Routes in-domain tickets via QLoRA 1.5B and escalates OOD / validation faults to Frontier.

    Routing policy:
      1. OOD Pre-Check: If the ticket contains a [RUNTIME POLICY ADDENDUM], bypass the
         fine-tuned 1.5B adapter (which overfits to the 12 static policies) and invoke the
         prompted frontier model directly.
      2. Fast Path: Invoke QLoRA 1.5B with the compact prompt (~85 tokens).
      3. Strict Guardrail: Validate strict JSON, enum bounds, and zero raw PII leakage.
      4. Fallback Path: On adapter error, timeout, malformed JSON, schema mismatch, or PII
         leak, automatically fall back to the Frontier model and validate its output.
    """

    def __init__(
        self,
        qlora_client: RouterModelClient,
        frontier_client: RouterModelClient,
        validator: RoutingValidator | None = None,
    ) -> None:
        self.qlora_client = qlora_client
        self.frontier_client = frontier_client
        self.validator = validator or RoutingValidator()

    def route(self, ticket: TicketInput) -> HybridRouteResult:
        trace: list[RouteTraceStep] = []

        # Stage 1: OOD runtime-addendum pre-router
        if is_ood_ticket(ticket):
            trace.append(
                RouteTraceStep(
                    stage="ood_detector",
                    model_key=None,
                    outcome="escalate_to_frontier",
                    latency_ms=0.1,
                    cost_usd=0.0,
                    detail="runtime_policy_addendum_detected",
                )
            )
            f_call = self.frontier_client.generate(ticket)
            return self._finalize_frontier(
                ticket=ticket,
                f_call=f_call,
                trace=trace,
                reason="ood_runtime_addendum",
                prior_latency_ms=0.1,
                prior_cost_usd=0.0,
                prior_prompt_tokens=0,
                prior_comp_tokens=0,
                status_on_ok="routed_frontier_ood",
            )

        # Stage 2: Fast path via QLoRA 1.5B
        q_call = self.qlora_client.generate(ticket)
        if q_call.error:
            trace.append(
                RouteTraceStep(
                    stage="qlora_primary",
                    model_key=q_call.model_key,
                    outcome="error",
                    latency_ms=q_call.latency_ms,
                    cost_usd=q_call.cost_usd,
                    detail=q_call.error,
                )
            )
            f_call = self.frontier_client.generate(ticket)
            return self._finalize_frontier(
                ticket=ticket,
                f_call=f_call,
                trace=trace,
                reason=f"qlora_error:{q_call.error}",
                prior_latency_ms=q_call.latency_ms,
                prior_cost_usd=q_call.cost_usd,
                prior_prompt_tokens=q_call.prompt_tokens,
                prior_comp_tokens=q_call.completion_tokens,
                status_on_ok="routed_frontier_fallback",
            )

        val = self.validator.validate(q_call.raw_output, ticket)
        if val.ok:
            trace.append(
                RouteTraceStep(
                    stage="qlora_primary",
                    model_key=q_call.model_key,
                    outcome="accepted",
                    latency_ms=q_call.latency_ms,
                    cost_usd=q_call.cost_usd,
                    detail="strict_json_and_pii_ok",
                )
            )
            return HybridRouteResult(
                ticket_id=ticket.ticket_id,
                status="routed_qlora",
                model_used=q_call.model_key,
                decision=val.decision,
                raw_output=q_call.raw_output,
                total_latency_ms=round(q_call.latency_ms, 2),
                total_cost_usd=round(q_call.cost_usd, 8),
                prompt_tokens=q_call.prompt_tokens,
                completion_tokens=q_call.completion_tokens,
                fallback_triggered=False,
                fallback_reason=None,
                trace=trace,
            )

        # Stage 3: Validation or PII leak failed on QLoRA -> fallback to Frontier
        trace.append(
            RouteTraceStep(
                stage="qlora_primary",
                model_key=q_call.model_key,
                outcome="rejected_by_guard",
                latency_ms=q_call.latency_ms,
                cost_usd=q_call.cost_usd,
                detail=f"{val.error_code}: {val.error_detail}",
            )
        )
        f_call = self.frontier_client.generate(ticket)
        return self._finalize_frontier(
            ticket=ticket,
            f_call=f_call,
            trace=trace,
            reason=f"qlora_guard_reject:{val.error_code}",
            prior_latency_ms=q_call.latency_ms,
            prior_cost_usd=q_call.cost_usd,
            prior_prompt_tokens=q_call.prompt_tokens,
            prior_comp_tokens=q_call.completion_tokens,
            status_on_ok="routed_frontier_fallback",
        )

    def _finalize_frontier(
        self,
        ticket: TicketInput,
        f_call: ModelCallResult,
        trace: list[RouteTraceStep],
        reason: str,
        prior_latency_ms: float,
        prior_cost_usd: float,
        prior_prompt_tokens: int,
        prior_comp_tokens: int,
        status_on_ok: str,
    ) -> HybridRouteResult:
        total_latency = round(prior_latency_ms + f_call.latency_ms, 2)
        total_cost = round(prior_cost_usd + f_call.cost_usd, 8)
        total_prompt = prior_prompt_tokens + f_call.prompt_tokens
        total_comp = prior_comp_tokens + f_call.completion_tokens

        if f_call.error:
            trace.append(
                RouteTraceStep(
                    stage="frontier_fallback",
                    model_key=f_call.model_key,
                    outcome="error",
                    latency_ms=f_call.latency_ms,
                    cost_usd=f_call.cost_usd,
                    detail=f_call.error,
                )
            )
            return HybridRouteResult(
                ticket_id=ticket.ticket_id,
                status="rejected",
                model_used=f_call.model_key,
                decision=None,
                raw_output=f_call.raw_output,
                total_latency_ms=total_latency,
                total_cost_usd=total_cost,
                prompt_tokens=total_prompt,
                completion_tokens=total_comp,
                fallback_triggered=True,
                fallback_reason=f"{reason}; frontier_error:{f_call.error}",
                trace=trace,
            )

        f_val = self.validator.validate(f_call.raw_output, ticket)
        trace.append(
            RouteTraceStep(
                stage="frontier_fallback",
                model_key=f_call.model_key,
                outcome="accepted" if f_val.ok else "rejected_by_guard",
                latency_ms=f_call.latency_ms,
                cost_usd=f_call.cost_usd,
                detail="strict_json_and_pii_ok" if f_val.ok else f"{f_val.error_code}: {f_val.error_detail}",
            )
        )
        return HybridRouteResult(
            ticket_id=ticket.ticket_id,
            status=status_on_ok if f_val.ok else "rejected",
            model_used=f_call.model_key,
            decision=f_val.decision if f_val.ok else None,
            raw_output=f_call.raw_output,
            total_latency_ms=total_latency,
            total_cost_usd=total_cost,
            prompt_tokens=total_prompt,
            completion_tokens=total_comp,
            fallback_triggered=True,
            fallback_reason=reason if f_val.ok else f"{reason}; frontier_guard:{f_val.error_code}",
            trace=trace,
        )
