"""Generates doc/architecture.excalidraw. Run from the repository root:

    python3 doc/make_architecture.py
    node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title(
    "QLoRA Small Model vs. Prompted Frontier — Training, Eval & Hybrid Router",
    "Black arrows: training, eval, and QLoRA fast path.   Red dashed arrows: OOD runtime addendum or JSON/PII guard fallback to Frontier.",
)

# Row 1: Offline Training & Head-to-Head Evaluation Plane
d.group(40, 110, 1550, 275, "Offline QLoRA Training & Head-to-Head Benchmark Plane")

d.box(
    "ds",
    70,
    195,
    210,
    115,
    "Seeded Dataset\n600 train / 100 test\n20 OOD addenda\n(HF Hub Dataset)",
    bg=BG_GRAY,
    size=15,
)
d.box(
    "gpu",
    380,
    145,
    295,
    100,
    "HF Jobs Cloud GPU (Nvidia A10G)\n4-bit NF4 QLoRA (r=16, alpha=32)\nBase 1.5B + Merged QLoRA Eval",
    bg=BG_GREEN,
    stroke=STROKE_GREEN,
    size=15,
)
d.box(
    "fapi",
    380,
    270,
    295,
    90,
    "HF Inference Router API\nPrompted Qwen2.5-72B-Instruct\nPrompted Llama-3.3-70B-Instruct",
    bg=BG_BLUE,
    stroke=STROKE_BLUE,
    size=15,
)
d.box(
    "hub",
    770,
    145,
    235,
    100,
    "HF Hub Model Repo\nLoRA Adapter Weights\nresults_gpu.json\npredictions_gpu.jsonl",
    bg=BG_YELLOW,
    stroke=STROKE_YELLOW,
    size=14,
)
d.box(
    "bench",
    1100,
    195,
    210,
    115,
    "Benchmark Aggregator\nExact Match & PII Guard\np50/p95 Latency\n$/1M Tokens & Breakeven",
    bg=BG_GRAY,
    size=14,
)
d.box(
    "ui",
    1390,
    195,
    175,
    115,
    "FastAPI + Static UI\nPareto Chart\nID vs OOD Table\nDiff Inspector",
    bg=BG_VIOLET,
    stroke=STROKE_VIOLET,
    size=15,
)

d.arrow(
    [(280, 225), (330, 225), (330, 195), (380, 195)],
    start="ds",
    end="gpu",
    label="train+eval",
    label_at=(290, 168),
)
d.arrow(
    [(280, 280), (330, 280), (330, 315), (380, 315)],
    start="ds",
    end="fapi",
    label="120 eval",
    label_at=(290, 322),
)
d.arrow(
    [(675, 195), (770, 195)],
    start="gpu",
    end="hub",
    label="push",
    label_at=(704, 170),
)
d.arrow(
    [(1005, 195), (1052, 195), (1052, 230), (1100, 230)],
    start="hub",
    end="bench",
    label="GPU JSON",
    label_at=(1010, 168),
)
d.arrow(
    [(675, 315), (1052, 315), (1052, 275), (1100, 275)],
    start="fapi",
    end="bench",
    label="frontier predictions + upstream usage.cost",
    label_at=(735, 322),
)
d.arrow(
    [(1310, 252), (1390, 252)],
    start="bench",
    end="ui",
    label="results",
    label_at=(1324, 226),
)

# Row 2: Online Hybrid Ticket Routing & Fault-Recovery Plane
d.group(40, 420, 1550, 420, "Online Hybrid Ticket Routing Plane (Fast Path vs. OOD & Guardrail Fallback)")

d.box(
    "ticket",
    70,
    565,
    180,
    105,
    "Incoming Ticket\nPOST /api/route\n(Metadata + Body\nwith PII)",
    bg=BG_GRAY,
    size=15,
)
d.box(
    "ood",
    330,
    565,
    210,
    105,
    "OOD Pre-Router\nDetects [RUNTIME\nPOLICY ADDENDUM]\nin <0.2 ms",
    bg=BG_YELLOW,
    stroke=STROKE_YELLOW,
    size=15,
)
d.box(
    "qlora",
    650,
    470,
    255,
    110,
    "QLoRA 1.5B Fast Path\nMerged bf16 Adapter\n~85-tok Compact Prompt\n12 Static Rules in Weights",
    bg=BG_GREEN,
    stroke=STROKE_GREEN,
    size=14,
)
d.box(
    "guard",
    1000,
    470,
    235,
    110,
    "RoutingValidator Guard\nStrict JSON (no fences)\nEnum & SLA Bounds\nZero Raw PII Leakage",
    bg=BG_BLUE,
    stroke=STROKE_BLUE,
    size=14,
)
d.box(
    "frontier",
    650,
    675,
    255,
    115,
    "Frontier Fallback\nQwen2.5-72B-Instruct\nFull 12-Rule + 3-Shot\nIn-Context OOD Reasoning",
    bg=BG_RED,
    stroke=RED,
    size=14,
)
d.box(
    "fguard",
    1000,
    675,
    235,
    115,
    "Frontier Output Guard\nOOD Schema Validation\nZero Raw PII Check\nAudit Trace Logged",
    bg=BG_RED,
    stroke=RED,
    size=14,
)
d.box(
    "out",
    1345,
    565,
    220,
    105,
    "Validated Decision\nqueue, severity, SLA,\npolicy_code, summary\n+ Routing Audit Trace",
    bg=BG_VIOLET,
    stroke=STROKE_VIOLET,
    size=14,
)

# Fast path (black solid)
d.arrow(
    [(250, 617), (330, 617)],
    start="ticket",
    end="ood",
    label="ticket",
    label_at=(268, 592),
)
d.arrow(
    [(540, 595), (595, 595), (595, 525), (650, 525)],
    start="ood",
    end="qlora",
    label="in-domain",
    label_at=(554, 496),
)
d.arrow(
    [(905, 525), (1000, 525)],
    start="qlora",
    end="guard",
    label="raw JSON",
    label_at=(915, 498),
)
d.arrow(
    [(1235, 525), (1290, 525), (1290, 595), (1345, 595)],
    start="guard",
    end="out",
    label="accepted",
    label_at=(1246, 498),
)

# Failure / OOD recovery path (red dashed)
d.arrow(
    [(540, 642), (595, 642), (595, 732), (650, 732)],
    start="ood",
    end="frontier",
    color=RED,
    dashed=True,
    label="OOD addendum",
    label_at=(518, 742),
)
d.arrow(
    [(1117, 580), (1117, 628), (777, 628), (777, 675)],
    start="guard",
    end="frontier",
    color=RED,
    dashed=True,
    label="malformed JSON / PII leak / timeout fallback",
    label_at=(785, 594),
)
d.arrow(
    [(905, 732), (1000, 732)],
    start="frontier",
    end="fguard",
    color=RED,
    dashed=True,
    label="JSON",
    label_at=(934, 706),
)
d.arrow(
    [(1235, 732), (1290, 732), (1290, 642), (1345, 642)],
    start="fguard",
    end="out",
    color=RED,
    dashed=True,
    label="recovered",
    label_at=(1242, 742),
)

d.save(str(pathlib.Path(__file__).resolve().parent / "architecture.excalidraw"))
print("Wrote doc/architecture.excalidraw")
