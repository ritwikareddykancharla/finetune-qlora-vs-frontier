"""Naive single-model baseline router without OOD pre-routing, schema validation, or fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qlora_bench.clients import ModelCallResult, RouterModelClient
from qlora_bench.metrics import parse_strict_json
from qlora_bench.schema import TicketInput


@dataclass(slots=True)
class BaselineRouteResult:
    """Output of the naive single-model baseline router."""

    ticket_id: str
    model_used: str
    raw_output: str
    parsed_decision: dict[str, Any] | None
    parse_error: str | None
    latency_ms: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int


class NaivePromptedRouter:
    """Baseline: forwards every ticket to a single model with no guardrails or fallback."""

    def __init__(self, client: RouterModelClient) -> None:
        self.client = client

    def route(self, ticket: TicketInput) -> BaselineRouteResult:
        call: ModelCallResult = self.client.generate(ticket)
        parsed, err = parse_strict_json(call.raw_output)
        return BaselineRouteResult(
            ticket_id=ticket.ticket_id,
            model_used=call.model_key,
            raw_output=call.raw_output,
            parsed_decision=parsed,
            parse_error=call.error or err,
            latency_ms=call.latency_ms,
            cost_usd=call.cost_usd,
            prompt_tokens=call.prompt_tokens,
            completion_tokens=call.completion_tokens,
        )
