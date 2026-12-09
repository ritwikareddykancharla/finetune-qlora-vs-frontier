"""Strict JSON, schema, enum, and PII-leakage validator for ticket routing outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from qlora_bench.metrics import parse_strict_json
from qlora_bench.rules import contains_raw_pii, extract_pii_tokens
from qlora_bench.schema import OODRoutingDecision, RoutingDecision, TicketInput


@dataclass(slots=True)
class ValidationResult:
    """Outcome of validating a raw model response for a ticket."""

    ok: bool
    decision: dict[str, Any] | None = None
    error_code: str | None = None
    error_detail: str | None = None
    leaked_pii: list[str] = field(default_factory=list)


class RoutingValidator:
    """Enforces strict JSON, schema compliance, enum bounds, and zero PII leakage."""

    def validate(self, raw_output: str, ticket: TicketInput) -> ValidationResult:
        parsed, parse_err = parse_strict_json(raw_output)
        if parsed is None:
            code = parse_err.split(":")[0] if parse_err else "parse_error"
            return ValidationResult(ok=False, error_code=code, error_detail=parse_err)

        known_pii = extract_pii_tokens(f"{ticket.subject} {ticket.body}")
        if contains_raw_pii(raw_output, known_pii):
            leaked = [tok for tok in known_pii if tok in raw_output]
            return ValidationResult(
                ok=False,
                error_code="pii_leak_detected",
                error_detail=f"Raw PII detected in model output ({len(leaked)} matched input tokens)",
                leaked_pii=leaked,
            )

        schema_cls = OODRoutingDecision if ticket.runtime_addendum else RoutingDecision
        try:
            validated = schema_cls.model_validate(parsed)
        except ValidationError as exc:
            return ValidationResult(
                ok=False,
                error_code="schema_validation_error",
                error_detail=exc.errors()[0]["msg"] if exc.errors() else str(exc),
            )

        return ValidationResult(ok=True, decision=validated.model_dump())


def is_ood_ticket(ticket: TicketInput) -> bool:
    """Detect whether a ticket carries a runtime policy addendum outside static fine-tune rules."""
    if ticket.runtime_addendum and ticket.runtime_addendum.strip():
        return True
    combined = f"{ticket.subject} {ticket.body}"
    return "[RUNTIME POLICY ADDENDUM]" in combined
