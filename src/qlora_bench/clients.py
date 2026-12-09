"""Model client interfaces: HF Router live client, real recorded-trace replay, and fault injector."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from qlora_bench.prompts import COMPACT_SYSTEM_PROMPT, FULL_POLICY_SYSTEM_PROMPT
from qlora_bench.rules import evaluate_in_domain_rules, format_ticket_prompt
from qlora_bench.schema import TicketInput


@dataclass(slots=True)
class ModelCallResult:
    """Raw output + telemetry from a single model inference call."""

    model_key: str
    raw_output: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    error: str | None = None


class RouterModelClient(Protocol):
    """Uniform synchronous interface for small QLoRA and frontier LLM clients."""

    model_key: str

    def generate(self, ticket: TicketInput) -> ModelCallResult:
        """Return raw JSON string and telemetry for a single ticket."""
        ...


class HFRouterClient:
    """Real OpenAI-compatible client targeting Hugging Face Inference Router."""

    def __init__(
        self,
        model_id: str,
        model_key: str,
        system_prompt: str = FULL_POLICY_SYSTEM_PROMPT,
        token: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model_id = model_id
        self.model_key = model_key
        self.system_prompt = system_prompt
        self.token = token or os.environ.get("HF_TOKEN")
        self.timeout_s = timeout_s
        self.url = "https://router.huggingface.co/v1/chat/completions"

    def generate(self, ticket: TicketInput) -> ModelCallResult:
        if not self.token:
            return ModelCallResult(
                model_key=self.model_key,
                raw_output="",
                latency_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                error="HF_TOKEN not configured",
            )
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": format_ticket_prompt(ticket)},
            ],
            "temperature": 0.0,
            "max_tokens": 180,
        }
        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                self.url,
                headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout_s,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            body = resp.json()
            text = (body["choices"][0]["message"]["content"] or "").strip()
            usage = body.get("usage") or {}
            return ModelCallResult(
                model_key=self.model_key,
                raw_output=text,
                latency_ms=round(latency_ms, 2),
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                cost_usd=float(usage.get("cost", 0.0) or 0.0),
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ModelCallResult(
                model_key=self.model_key,
                raw_output="",
                latency_ms=round(latency_ms, 2),
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                error=str(exc),
            )


class RecordedTraceClient:
    """Replays real recorded GPU/frontier benchmark traces by ticket_id for offline eval & tests."""

    def __init__(
        self,
        model_key: str,
        records_by_id: dict[str, dict[str, Any]],
        gpu_hourly_rate_usd: float | None = None,
        fallback_deterministic: bool = True,
    ) -> None:
        self.model_key = model_key
        self._records = records_by_id
        self._gpu_hourly_rate_usd = gpu_hourly_rate_usd
        self._fallback_deterministic = fallback_deterministic

    @classmethod
    def from_jsonl_files(
        cls,
        model_key: str,
        paths: list[Path],
        gpu_hourly_rate_usd: float | None = None,
    ) -> "RecordedTraceClient":
        records: dict[str, dict[str, Any]] = {}
        for path in paths:
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("model") == model_key:
                    records[rec["id"]] = rec
        return cls(model_key=model_key, records_by_id=records, gpu_hourly_rate_usd=gpu_hourly_rate_usd)

    def generate(self, ticket: TicketInput) -> ModelCallResult:
        rec = self._records.get(ticket.ticket_id)
        if rec is not None:
            latency_ms = float(rec.get("latency_ms", 0.0))
            cost_usd = float(rec.get("cost_usd", 0.0))
            if cost_usd == 0.0 and self._gpu_hourly_rate_usd is not None:
                cost_usd = (latency_ms / 1000.0 / 3600.0) * self._gpu_hourly_rate_usd
            return ModelCallResult(
                model_key=self.model_key,
                raw_output=str(rec.get("raw_output", "")),
                latency_ms=latency_ms,
                prompt_tokens=int(rec.get("prompt_tokens", 0)),
                completion_tokens=int(rec.get("completion_tokens", 0)),
                cost_usd=cost_usd,
                error=rec.get("api_error"),
            )
        if not self._fallback_deterministic:
            return ModelCallResult(
                model_key=self.model_key,
                raw_output="",
                latency_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                error=f"ticket_id {ticket.ticket_id} not in recorded trace",
            )
        # Fallback for ad-hoc synthetic tickets submitted to POST /api/route when offline
        decision = evaluate_in_domain_rules(ticket)
        raw = json.dumps(decision.model_dump(), ensure_ascii=False)
        prompt_tokens = len(COMPACT_SYSTEM_PROMPT.split()) + len(format_ticket_prompt(ticket).split())
        return ModelCallResult(
            model_key=self.model_key,
            raw_output=raw,
            latency_ms=145.0,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(raw.split()),
            cost_usd=0.000032,
        )


class FaultInjectingClient:
    """Wraps a RouterModelClient to deterministically inject faults for resilience tests."""

    def __init__(
        self,
        inner: RouterModelClient,
        fault_mode: str | None = None,
        fault_ticket_ids: set[str] | None = None,
    ) -> None:
        self.inner = inner
        self.model_key = inner.model_key
        self.fault_mode = fault_mode
        self.fault_ticket_ids = fault_ticket_ids

    def generate(self, ticket: TicketInput) -> ModelCallResult:
        should_fault = self.fault_mode is not None and (
            self.fault_ticket_ids is None or ticket.ticket_id in self.fault_ticket_ids
        )
        if not should_fault:
            return self.inner.generate(ticket)

        if self.fault_mode == "malformed_json":
            return ModelCallResult(
                model_key=self.model_key,
                raw_output='{"queue": "infra-sre", "severity": "SEV1", "sla_hours":',
                latency_ms=95.0,
                prompt_tokens=180,
                completion_tokens=18,
                cost_usd=0.00002,
            )
        if self.fault_mode == "markdown_fence":
            base = self.inner.generate(ticket)
            return ModelCallResult(
                model_key=self.model_key,
                raw_output=f"```json\n{base.raw_output}\n```",
                latency_ms=base.latency_ms,
                prompt_tokens=base.prompt_tokens,
                completion_tokens=base.completion_tokens + 4,
                cost_usd=base.cost_usd,
            )
        if self.fault_mode == "pii_leak":
            base = self.inner.generate(ticket)
            leaked = json.dumps(
                {
                    "queue": "support-l2",
                    "severity": "SEV3",
                    "sla_hours": 24,
                    "requires_escalation": False,
                    "policy_code": "POL-STD-12",
                    "redacted_summary": f"Leaked raw ticket body: {ticket.body[:80]}",
                }
            )
            return ModelCallResult(
                model_key=self.model_key,
                raw_output=leaked,
                latency_ms=base.latency_ms,
                prompt_tokens=base.prompt_tokens,
                completion_tokens=42,
                cost_usd=base.cost_usd,
            )
        if self.fault_mode == "timeout":
            return ModelCallResult(
                model_key=self.model_key,
                raw_output="",
                latency_ms=2500.0,
                prompt_tokens=180,
                completion_tokens=0,
                cost_usd=0.0,
                error="adapter_inference_timeout_2500ms",
            )
        if self.fault_mode == "invalid_enum":
            return ModelCallResult(
                model_key=self.model_key,
                raw_output=json.dumps(
                    {
                        "queue": "unknown-hallucinated-queue",
                        "severity": "SEV9",
                        "sla_hours": 999,
                        "requires_escalation": False,
                        "policy_code": "POL-FAKE-99",
                        "redacted_summary": "Hallucinated enum response for fault injection test.",
                    }
                ),
                latency_ms=110.0,
                prompt_tokens=180,
                completion_tokens=36,
                cost_usd=0.000025,
            )
        return self.inner.generate(ticket)
