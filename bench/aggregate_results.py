"""Merge real GPU QLoRA results + real HF Router frontier results + Hybrid Router evaluation.

Downloads results_gpu.json and predictions_gpu.jsonl from HF Hub if --download is passed,
re-scores all 4 models uniformly with qlora_bench.metrics.score_prediction, runs the
HybridTicketRouter (plus fault-injection experiments) over the real recorded predictions,
and writes bench/results/results.json + ui/data/ bundles.

Usage:
    uv run python bench/aggregate_results.py --download
    uv run python bench/aggregate_results.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from qlora_bench.clients import FaultInjectingClient, RecordedTraceClient
from qlora_bench.hybrid_router import HybridTicketRouter
from qlora_bench.metrics import (
    aggregate_metrics,
    compute_breakeven_tickets,
    score_prediction,
)
from qlora_bench.schema import TicketInput

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "bench" / "data"
RESULTS_DIR = REPO_ROOT / "bench" / "results"
UI_DATA_DIR = REPO_ROOT / "ui" / "data"
ADAPTER_REPO_ID = os.environ.get("ADAPTER_REPO_ID", "ritwika96/qwen25-1.5b-sla-router-qlora")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _download_gpu_artifacts(repo_id: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("results_gpu.json", "predictions_gpu.jsonl"):
        local = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="model", force_download=True)
        shutil.copy2(local, RESULTS_DIR / fname)
        print(f"Downloaded {repo_id}/{fname} -> {RESULTS_DIR / fname}")


def _rescore_records(
    records: list[dict[str, Any]],
    examples_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    updated: list[dict[str, Any]] = []
    for rec in records:
        ex = examples_by_id[rec["id"]]
        rec = dict(rec)
        rec["score"] = score_prediction(rec["raw_output"], ex["ground_truth"], ex.get("pii_values", []))
        updated.append(rec)
    return updated


def _eval_hybrid_on_real_traces(
    all_examples: list[dict[str, Any]],
    gpu_preds: list[dict[str, Any]],
    frontier_preds: list[dict[str, Any]],
    gpu_hourly_rate_usd: float,
    qlora_batch_tok_s: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    qlora_map = {r["id"]: r for r in gpu_preds if r["model"] == "qlora_qwen25_1.5b"}
    frontier_map = {r["id"]: r for r in frontier_preds if r["model"] == "frontier_qwen25_72b"}

    q_client = RecordedTraceClient("qlora_qwen25_1.5b", qlora_map, gpu_hourly_rate_usd=gpu_hourly_rate_usd)
    f_client = RecordedTraceClient("frontier_qwen25_72b", frontier_map)
    router = HybridTicketRouter(qlora_client=q_client, frontier_client=f_client)

    hybrid_records: list[dict[str, Any]] = []
    fallback_counts = {"routed_qlora": 0, "routed_frontier_ood": 0, "routed_frontier_fallback": 0, "rejected": 0}

    for ex in all_examples:
        ticket = TicketInput.model_validate(ex["ticket"])
        res = router.route(ticket)
        fallback_counts[res.status] = fallback_counts.get(res.status, 0) + 1
        sc = score_prediction(res.raw_output, ex["ground_truth"], ex.get("pii_values", []))
        hybrid_records.append(
            {
                "model": "hybrid_qlora_plus_frontier",
                "id": ex["id"],
                "split": ex["split"],
                "status": res.status,
                "model_used": res.model_used,
                "fallback_triggered": res.fallback_triggered,
                "fallback_reason": res.fallback_reason,
                "latency_ms": res.total_latency_ms,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "cost_usd": res.total_cost_usd,
                "raw_output": res.raw_output,
                "ground_truth": ex["ground_truth"],
                "rule_tags": ex.get("rule_tags", []),
                "score": sc,
            }
        )

    id_recs = [r for r in hybrid_records if r["split"] == "test"]
    ood_recs = [r for r in hybrid_records if r["split"] == "ood"]
    id_cost = sum(float(r["cost_usd"]) for r in id_recs)
    ood_cost = sum(float(r["cost_usd"]) for r in ood_recs)

    # Fault-injection verification across 5 fault modes on 10 in-domain tickets each
    sample_id_examples = [ex for ex in all_examples if ex["split"] == "test"][:10]
    fault_modes = ("malformed_json", "markdown_fence", "pii_leak", "timeout", "invalid_enum")
    fault_report: dict[str, Any] = {}
    for mode in fault_modes:
        fq = FaultInjectingClient(q_client, fault_mode=mode)
        f_router = HybridTicketRouter(qlora_client=fq, frontier_client=f_client)
        caught = 0
        recovered_valid = 0
        recovered_exact = 0
        for ex in sample_id_examples:
            t = TicketInput.model_validate(ex["ticket"])
            rr = f_router.route(t)
            if rr.fallback_triggered:
                caught += 1
            if rr.status == "routed_frontier_fallback" and rr.decision is not None:
                recovered_valid += 1
            sc = score_prediction(rr.raw_output, ex["ground_truth"], ex.get("pii_values", []))
            if sc["exact_match"]:
                recovered_exact += 1
        fault_report[mode] = {
            "injected_tickets": len(sample_id_examples),
            "faults_caught_by_guard": caught,
            "recovered_valid_json": recovered_valid,
            "recovered_exact_match": recovered_exact,
            "recovery_rate": round(recovered_valid / len(sample_id_examples), 4),
        }

    hybrid_summary = {
        "display_name": "Hybrid Router (QLoRA 1.5B + OOD/Guard -> Qwen2.5-72B)",
        "model_id": "ritwika96/qwen25-1.5b-sla-router-qlora + Qwen/Qwen2.5-72B-Instruct",
        "prompt_mode": "hybrid_compact_plus_ood_fallback",
        "routing_breakdown": fallback_counts,
        "in_domain": aggregate_metrics(
            id_recs,
            total_cost_usd=id_cost,
            gpu_hourly_rate_usd=gpu_hourly_rate_usd,
            batch_throughput_tok_s=qlora_batch_tok_s,
        ),
        "ood": aggregate_metrics(ood_recs, total_cost_usd=ood_cost),
    }
    return hybrid_summary, hybrid_records, fault_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download GPU artifacts from HF Hub first")
    parser.add_argument("--hf-job-id", default=os.environ.get("HF_JOB_ID", ""))
    args = parser.parse_args()

    if args.download:
        _download_gpu_artifacts(ADAPTER_REPO_ID)

    test_data = _load_jsonl(DATA_DIR / "test.jsonl")
    ood_data = _load_jsonl(DATA_DIR / "ood.jsonl")
    all_examples = test_data + ood_data
    examples_by_id = {ex["id"]: ex for ex in all_examples}

    gpu_raw = json.loads((RESULTS_DIR / "results_gpu.json").read_text(encoding="utf-8"))
    frontier_raw = json.loads((RESULTS_DIR / "results_frontier.json").read_text(encoding="utf-8"))

    gpu_preds = _rescore_records(_load_jsonl(RESULTS_DIR / "predictions_gpu.jsonl"), examples_by_id)
    frontier_preds = _rescore_records(_load_jsonl(RESULTS_DIR / "predictions_frontier.jsonl"), examples_by_id)
    _write_jsonl(RESULTS_DIR / "predictions_gpu.jsonl", gpu_preds)
    _write_jsonl(RESULTS_DIR / "predictions_frontier.jsonl", frontier_preds)

    gpu_rate = float(gpu_raw["hardware"]["gpu_hourly_rate_usd"])
    base_batch_tps = float(gpu_raw["models"]["base_qwen25_1.5b"]["in_domain"]["batch16_completion_tok_per_sec"])
    qlora_batch_tps = float(gpu_raw["models"]["qlora_qwen25_1.5b"]["in_domain"]["batch16_completion_tok_per_sec"])

    models: dict[str, Any] = {}

    for key, batch_tps in (("base_qwen25_1.5b", base_batch_tps), ("qlora_qwen25_1.5b", qlora_batch_tps)):
        meta = gpu_raw["models"][key]
        id_recs = [r for r in gpu_preds if r["model"] == key and r["split"] == "test"]
        ood_recs = [r for r in gpu_preds if r["model"] == key and r["split"] == "ood"]
        id_agg = aggregate_metrics(id_recs, gpu_hourly_rate_usd=gpu_rate, batch_throughput_tok_s=batch_tps)
        ood_agg = aggregate_metrics(ood_recs, gpu_hourly_rate_usd=gpu_rate, batch_throughput_tok_s=batch_tps)
        id_agg["batch16_completion_tok_per_sec"] = round(batch_tps, 1)
        ood_agg["batch16_completion_tok_per_sec"] = round(batch_tps, 1)
        models[key] = {
            "display_name": meta["display_name"],
            "model_id": meta["model_id"],
            "prompt_mode": meta["prompt_mode"],
            "source": f"Real Cloud GPU ({gpu_raw['hardware']['gpu_name']}, HF Jobs {gpu_raw['hardware']['hf_flavor']})",
            "in_domain": id_agg,
            "ood": ood_agg,
        }

    for key in ("frontier_qwen25_72b", "frontier_llama33_70b"):
        meta = frontier_raw["models"][key]
        id_recs = [r for r in frontier_preds if r["model"] == key and r["split"] == "test"]
        ood_recs = [r for r in frontier_preds if r["model"] == key and r["split"] == "ood"]
        id_cost = sum(float(r["cost_usd"]) for r in id_recs)
        ood_cost = sum(float(r["cost_usd"]) for r in ood_recs)
        models[key] = {
            "display_name": meta["display_name"],
            "model_id": meta["model_id"],
            "prompt_mode": meta["prompt_mode"],
            "source": f"Real HF Inference Router ({frontier_raw['endpoint']})",
            "api_errors": meta.get("api_errors", 0),
            "in_domain": aggregate_metrics(id_recs, total_cost_usd=id_cost),
            "ood": aggregate_metrics(ood_recs, total_cost_usd=ood_cost),
        }

    hybrid_summary, hybrid_preds, fault_report = _eval_hybrid_on_real_traces(
        all_examples, gpu_preds, frontier_preds, gpu_rate, qlora_batch_tps
    )
    hybrid_summary["source"] = "Hybrid Pipeline over Real QLoRA + Real Qwen2.5-72B Traces"
    models["hybrid_qlora_plus_frontier"] = hybrid_summary
    _write_jsonl(RESULTS_DIR / "predictions_hybrid.jsonl", hybrid_preds)

    # Economics & break-even calculation
    train_cost = float(gpu_raw["training"]["training_cost_usd"])
    qlora_b16_10k = float(models["qlora_qwen25_1.5b"]["in_domain"]["batched_cost_per_10k_tickets_usd"] or 0.0)
    qlora_b1_10k = float(models["qlora_qwen25_1.5b"]["in_domain"]["cost_per_10k_tickets_usd"])
    qwen72_10k = float(models["frontier_qwen25_72b"]["in_domain"]["cost_per_10k_tickets_usd"])
    llama70_10k = float(models["frontier_llama33_70b"]["in_domain"]["cost_per_10k_tickets_usd"])

    economics = {
        "training_cost_usd": train_cost,
        "training_wall_clock_seconds": gpu_raw["training"]["wall_clock_seconds"],
        "breakeven_tickets_vs_qwen72b_batched": compute_breakeven_tickets(train_cost, qlora_b16_10k, qwen72_10k),
        "breakeven_tickets_vs_llama70b_batched": compute_breakeven_tickets(train_cost, qlora_b16_10k, llama70_10k),
        "breakeven_tickets_vs_qwen72b_batch1": compute_breakeven_tickets(train_cost, qlora_b1_10k, qwen72_10k),
        "breakeven_tickets_vs_llama70b_batch1": compute_breakeven_tickets(train_cost, qlora_b1_10k, llama70_10k),
        "prompt_token_reduction_factor": round(
            models["frontier_qwen25_72b"]["in_domain"]["avg_prompt_tokens"]
            / max(models["qlora_qwen25_1.5b"]["in_domain"]["avg_prompt_tokens"], 1.0),
            2,
        ),
    }

    merged = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "repo": gpu_raw["training"]["dataset_repo"],
            "seed": 20260401,
            "train_count": 600,
            "test_count": len(test_data),
            "ood_count": len(ood_data),
        },
        "hf_job_id": args.hf_job_id or gpu_raw.get("hf_job_id", ""),
        "hardware": gpu_raw["hardware"],
        "training": gpu_raw["training"],
        "economics": economics,
        "fault_injection": fault_report,
        "models": models,
    }

    (RESULTS_DIR / "results.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    # Build compact UI data bundle (works both via FastAPI and as static files)
    UI_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (UI_DATA_DIR / "results.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    # Side-by-side ticket diff bundle for UI inspector (all 120 eval tickets)
    preds_by_id: dict[str, dict[str, Any]] = {}
    for ex in all_examples:
        preds_by_id[ex["id"]] = {
            "id": ex["id"],
            "split": ex["split"],
            "subject": ex["ticket"]["subject"],
            "category": ex["ticket"]["category"],
            "region": ex["ticket"]["region"],
            "tier": ex["ticket"]["tenant_tier"],
            "runtime_addendum": ex["ticket"].get("runtime_addendum"),
            "rule_tags": ex.get("rule_tags", []),
            "ground_truth": ex["ground_truth"],
            "models": {},
        }
    for rec in gpu_preds + frontier_preds + hybrid_preds:
        preds_by_id[rec["id"]]["models"][rec["model"]] = {
            "exact_match": rec["score"]["exact_match"],
            "structured_match": rec["score"]["structured_match"],
            "json_valid": rec["score"]["json_valid"],
            "pii_pass": rec["score"]["pii_redaction_pass"],
            "parse_error": rec["score"]["parse_error"],
            "field_matches": rec["score"]["field_matches"],
            "parsed": rec["score"]["parsed"],
            "raw_output": rec["raw_output"],
            "latency_ms": rec["latency_ms"],
            "prompt_tokens": rec["prompt_tokens"],
            "completion_tokens": rec["completion_tokens"],
            "fallback_triggered": rec.get("fallback_triggered", False),
            "fallback_reason": rec.get("fallback_reason"),
        }

    (UI_DATA_DIR / "diffs.json").write_text(
        json.dumps(list(preds_by_id.values()), indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== FINAL MERGED HEAD-TO-HEAD SUMMARY ===")
    for mk, mv in models.items():
        id_m = mv["in_domain"]
        ood_m = mv["ood"]
        c1m = id_m.get("batched_cost_per_1m_tokens_usd") or id_m["cost_per_1m_tokens_usd"]
        print(
            f"{mk:28s} | ID exact={id_m['exact_match_rate']*100:5.1f}% json={id_m['json_valid_rate']*100:5.1f}% "
            f"p50={id_m['latency_p50_ms']:6.1f}ms $/1M=${c1m:.4f} | OOD exact={ood_m['exact_match_rate']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
