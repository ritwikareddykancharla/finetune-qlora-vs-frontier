"""FastAPI server exposing benchmark results, prediction diffs, hybrid routing API, and static UI."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from qlora_bench.clients import FaultInjectingClient, RecordedTraceClient
from qlora_bench.hybrid_router import HybridTicketRouter
from qlora_bench.schema import TicketInput

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "bench" / "results"
DATA_DIR = REPO_ROOT / "bench" / "data"
UI_DIR = REPO_ROOT / "ui"
DOC_DIR = REPO_ROOT / "doc"


class RouteRequest(BaseModel):
    ticket: TicketInput
    inject_fault: str | None = None


def _load_results(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    path = results_dir / "results.json"
    if not path.exists():
        return {"status": "no_results_yet", "models": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_all_predictions(results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for name in ("predictions_gpu.jsonl", "predictions_frontier.jsonl"):
        p = results_dir / name
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
    return records


def create_app(results_dir: Path = RESULTS_DIR, ui_dir: Path = UI_DIR) -> FastAPI:
    app = FastAPI(
        title="QLoRA Fine-Tuned Small Model vs. Prompted Frontier Benchmark",
        version="0.1.0",
        description="Real cloud-GPU QLoRA benchmark, prediction diff explorer, and hybrid ticket router API.",
    )

    pred_paths = [results_dir / "predictions_gpu.jsonl", results_dir / "predictions_frontier.jsonl"]
    qlora_client = RecordedTraceClient.from_jsonl_files(
        "qlora_qwen25_1.5b", pred_paths, gpu_hourly_rate_usd=0.80
    )
    frontier_client = RecordedTraceClient.from_jsonl_files("frontier_qwen25_72b", pred_paths)
    default_router = HybridTicketRouter(qlora_client=qlora_client, frontier_client=frontier_client)

    @app.get("/health")
    def health() -> dict[str, Any]:
        res = _load_results(results_dir)
        return {
            "status": "ok",
            "results_loaded": "models" in res and len(res.get("models", {})) > 0,
            "models_available": sorted(res.get("models", {}).keys()),
        }

    @app.get("/api/results")
    def get_results() -> JSONResponse:
        return JSONResponse(_load_results(results_dir))

    @app.get("/api/predictions")
    def get_predictions(
        model: str | None = Query(default=None),
        split: str | None = Query(default=None),
        only_errors: bool = Query(default=False),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        preds = _load_all_predictions(results_dir)
        if model:
            preds = [p for p in preds if p.get("model") == model]
        if split:
            preds = [p for p in preds if p.get("split") == split]
        if only_errors:
            preds = [p for p in preds if not p.get("score", {}).get("exact_match", False)]
        return {"count": len(preds[:limit]), "total_matching": len(preds), "items": preds[:limit]}

    @app.get("/api/diff/{ticket_id}")
    def get_ticket_diff(ticket_id: str) -> dict[str, Any]:
        preds = [p for p in _load_all_predictions(results_dir) if p.get("id") == ticket_id]
        if not preds:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found in predictions")
        by_model = {p["model"]: p for p in preds}
        return {
            "ticket_id": ticket_id,
            "split": preds[0].get("split"),
            "ground_truth": preds[0].get("ground_truth"),
            "rule_tags": preds[0].get("rule_tags", []),
            "models": by_model,
        }

    @app.post("/api/route")
    def route_ticket(req: RouteRequest) -> dict[str, Any]:
        if req.inject_fault:
            fault_q = FaultInjectingClient(qlora_client, fault_mode=req.inject_fault)
            router = HybridTicketRouter(qlora_client=fault_q, frontier_client=frontier_client)
        else:
            router = default_router
        res = router.route(req.ticket)
        return dataclasses.asdict(res)

    @app.get("/api/architecture.svg")
    def architecture_svg() -> FileResponse:
        svg_path = DOC_DIR / "architecture.svg"
        if not svg_path.exists():
            raise HTTPException(status_code=404, detail="architecture.svg not rendered yet")
        return FileResponse(svg_path, media_type="image/svg+xml")

    if ui_dir.exists():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app


app = create_app()
