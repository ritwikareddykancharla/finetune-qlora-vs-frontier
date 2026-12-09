# API Specification

Base URL (local): `http://localhost:8000`

All JSON endpoints return `application/json`. Static dashboard files are served from `/` when `ui/` is present.

---

## `GET /health`

Returns service liveness and whether benchmark results are loaded.

**Response `200 OK`**
```json
{
  "status": "ok",
  "results_loaded": true,
  "models_available": [
    "base_qwen25_1.5b",
    "frontier_llama33_70b",
    "frontier_qwen25_72b",
    "hybrid_qlora_plus_frontier",
    "qlora_qwen25_1.5b"
  ]
}
```

---

## `GET /api/results`

Returns the complete merged benchmark JSON (`bench/results/results.json`), including GPU hardware telemetry, QLoRA training hyperparameters and loss history, head-to-head in-domain and OOD metrics for all 5 systems, break-even economics, and fault-injection recovery rates.

**Response `200 OK`**
- Schema mirrors `bench/results/results.json`.

---

## `GET /api/predictions`

Query recorded per-ticket predictions across GPU and frontier models.

**Query Parameters**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | string | `null` | Filter by model key (`base_qwen25_1.5b`, `qlora_qwen25_1.5b`, `frontier_llama33_70b`, `frontier_qwen25_72b`). |
| `split` | string | `null` | Filter by `test` (in-domain) or `ood`. |
| `only_errors` | bool | `false` | Return only predictions where `exact_match == false`. |
| `limit` | int | `100` | Maximum items returned (`1..500`). |

**Response `200 OK`**
```json
{
  "count": 20,
  "total_matching": 20,
  "items": [
    {
      "model": "qlora_qwen25_1.5b",
      "id": "TST-0001",
      "split": "test",
      "latency_ms": 512.4,
      "prompt_tokens": 204,
      "completion_tokens": 68,
      "raw_output": "{\"queue\": \"infra-sre\", ...}",
      "ground_truth": {"queue": "infra-sre", "...": "..."},
      "score": {"exact_match": true, "json_valid": true, "pii_redaction_pass": true}
    }
  ]
}
```

---

## `GET /api/diff/{ticket_id}`

Returns side-by-side ground truth and per-model predictions for a single ticket ID (e.g., `TST-0031` or `OOD-0009`).

**Responses**
- `200 OK`: `{ ticket_id, split, ground_truth, rule_tags, models }`
- `404 Not Found`: `{ "detail": "Ticket <id> not found in predictions" }`

---

## `POST /api/route`

Routes a ticket through `HybridTicketRouter` (OOD pre-router -> QLoRA 1.5B fast path -> `RoutingValidator` strict JSON & PII guard -> automatic Frontier 72B fallback). Supports optional deterministic fault injection via `inject_fault`.

**Request Body**
```json
{
  "ticket": {
    "ticket_id": "LIVE-001",
    "tenant_tier": "enterprise",
    "region": "EU",
    "category": "outage",
    "affected_users": 40,
    "amount_usd": 0,
    "impact_scope": "critical",
    "quarter_end_freeze": false,
    "vip_account": false,
    "data_exposure": true,
    "subject": "EU API 500 leaking user emails",
    "body": "SRE jane.doe@aldergrid.io saw leaks on ACCT-554433 from 203.0.113.19.",
    "runtime_addendum": null
  },
  "inject_fault": null
}
```

Supported `inject_fault` values: `null`, `"malformed_json"`, `"markdown_fence"`, `"pii_leak"`, `"timeout"`, `"invalid_enum"`.

**Response `200 OK`**
```json
{
  "ticket_id": "LIVE-001",
  "status": "routed_qlora",
  "model_used": "qlora_qwen25_1.5b",
  "decision": {
    "queue": "data-privacy",
    "severity": "SEV1",
    "sla_hours": 4,
    "requires_escalation": true,
    "policy_code": "POL-GDPR-02",
    "redacted_summary": "EU API 500 leaking user emails (EU/enterprise): SRE [EMAIL] saw leaks on [ACCT] from [IP]"
  },
  "total_latency_ms": 145.0,
  "total_cost_usd": 0.000032,
  "fallback_triggered": false,
  "fallback_reason": null,
  "trace": [
    {
      "stage": "qlora_primary",
      "model_key": "qlora_qwen25_1.5b",
      "outcome": "accepted",
      "latency_ms": 145.0,
      "cost_usd": 0.000032,
      "detail": "strict_json_and_pii_ok"
    }
  ]
}
```

**Error Responses**
- `422 Unprocessable Entity`: Invalid `TicketInput` schema (e.g., negative `affected_users`, unknown `region`).

---

## `GET /api/architecture.svg`

Serves the rendered Excalidraw architecture SVG (`doc/architecture.svg`) with `image/svg+xml`. Returns `404 Not Found` if not yet rendered.
