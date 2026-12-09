"""Evaluate prompted frontier models (Qwen2.5-72B & Llama-3.3-70B) via HF Router API.

Measures real exact-match accuracy, strict JSON validity, PII redaction pass rate,
end-to-end latency (p50/p95), and actual upstream USD cost on the exact same
100 in-domain + 20 OOD tickets evaluated on the L4 GPU.

Usage:
    uv run python bench/eval_frontier.py
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from qlora_bench.metrics import aggregate_metrics, score_prediction
from qlora_bench.prompts import FULL_POLICY_SYSTEM_PROMPT

ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

FRONTIER_MODELS = [
    {
        "key": "frontier_qwen25_72b",
        "display_name": "Prompted Qwen2.5-72B-Instruct (3-Shot Policy)",
        "model_id": "Qwen/Qwen2.5-72B-Instruct",
    },
    {
        "key": "frontier_llama33_70b",
        "display_name": "Prompted Llama-3.3-70B-Instruct (3-Shot Policy)",
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
    },
]


def _get_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    cache_path = Path.home() / ".cache" / "huggingface" / "token"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8").strip()
    raise RuntimeError("HF_TOKEN environment variable or ~/.cache/huggingface/token is required")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def _eval_single(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    model_cfg: dict[str, str],
    ex: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "model": model_cfg["model_id"],
        "messages": [
            {"role": "system", "content": FULL_POLICY_SYSTEM_PROMPT},
            {"role": "user", "content": ex["prompt_text"]},
        ],
        "temperature": 0.0,
        "max_tokens": 180,
    }

    last_err = ""
    for attempt in range(5):
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(ROUTER_URL, json=payload, timeout=60.0)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    body = resp.json()
                    msg = body["choices"][0]["message"]["content"] or ""
                    usage = body.get("usage") or {}
                    prompt_toks = int(usage.get("prompt_tokens", 0))
                    comp_toks = int(usage.get("completion_tokens", 0))
                    cost_usd = float(usage.get("cost", 0.0) or 0.0)
                    sc = score_prediction(msg, ex["ground_truth"], ex.get("pii_values", []))
                    return {
                        "model": model_cfg["key"],
                        "model_id": model_cfg["model_id"],
                        "id": ex["id"],
                        "split": ex["split"],
                        "latency_ms": round(latency_ms, 2),
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "cost_usd": cost_usd,
                        "raw_output": msg.strip(),
                        "ground_truth": ex["ground_truth"],
                        "rule_tags": ex.get("rule_tags", []),
                        "score": sc,
                        "api_error": None,
                    }
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
        await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))

    return {
        "model": model_cfg["key"],
        "model_id": model_cfg["model_id"],
        "id": ex["id"],
        "split": ex["split"],
        "latency_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
        "raw_output": "",
        "ground_truth": ex["ground_truth"],
        "rule_tags": ex.get("rule_tags", []),
        "score": score_prediction("", ex["ground_truth"], ex.get("pii_values", [])),
        "api_error": last_err,
    }


async def run_all() -> None:
    token = _get_hf_token()
    test_data = _load_jsonl(DATA_DIR / "test.jsonl")
    ood_data = _load_jsonl(DATA_DIR / "ood.jsonl")
    eval_all = test_data + ood_data
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    sem = asyncio.Semaphore(4)
    all_predictions: list[dict[str, Any]] = []
    models_summary: dict[str, Any] = {}

    async with httpx.AsyncClient(headers=headers) as client:
        for cfg in FRONTIER_MODELS:
            print(f"Evaluating {cfg['model_id']} on {len(eval_all)} tickets...", flush=True)
            t0 = time.perf_counter()
            tasks = [_eval_single(client, sem, cfg, ex) for ex in eval_all]
            recs = await asyncio.gather(*tasks)
            elapsed_s = time.perf_counter() - t0
            all_predictions.extend(recs)

            id_recs = [r for r in recs if r["split"] == "test"]
            ood_recs = [r for r in recs if r["split"] == "ood"]
            id_cost = sum(float(r["cost_usd"]) for r in id_recs)
            ood_cost = sum(float(r["cost_usd"]) for r in ood_recs)

            id_agg = aggregate_metrics(id_recs, total_cost_usd=id_cost)
            ood_agg = aggregate_metrics(ood_recs, total_cost_usd=ood_cost)
            api_errors = sum(1 for r in recs if r["api_error"])

            models_summary[cfg["key"]] = {
                "display_name": cfg["display_name"],
                "model_id": cfg["model_id"],
                "prompt_mode": "full_policy_3shot",
                "endpoint": ROUTER_URL,
                "api_errors": api_errors,
                "wall_clock_seconds": round(elapsed_s, 2),
                "in_domain": id_agg,
                "ood": ood_agg,
            }
            print(
                f"[{cfg['key']}] done in {elapsed_s:.1f}s (errors={api_errors}) | "
                f"ID exact={id_agg['exact_match_rate']:.3f} json={id_agg['json_valid_rate']:.3f} "
                f"p50={id_agg['latency_p50_ms']}ms $/1M=${id_agg['cost_per_1m_tokens_usd']} | "
                f"OOD exact={ood_agg['exact_match_rate']:.3f}",
                flush=True,
            )

    out_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": ROUTER_URL,
        "models": models_summary,
    }
    (RESULTS_DIR / "results_frontier.json").write_text(
        json.dumps(out_summary, indent=2) + "\n", encoding="utf-8"
    )
    with (RESULTS_DIR / "predictions_frontier.jsonl").open("w", encoding="utf-8") as fh:
        for rec in all_predictions:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("Saved bench/results/results_frontier.json and predictions_frontier.jsonl", flush=True)


if __name__ == "__main__":
    asyncio.run(run_all())
