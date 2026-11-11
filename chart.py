"""Draws results/ndcg-vs-dims.png from results/quality-eg1.json and results/quality-eg2.json.

    python chart.py

Two small multiples (CodeSearchNet averaged over 6 languages, and CosQA), NDCG@10 at each vector
size for both models. Rendered as SVG in a page and screenshotted with headless Chrome or Edge.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
DIMS = ["768", "512", "256", "128"]
CSN = ["csn-python", "csn-javascript", "csn-go", "csn-ruby", "csn-java", "csn-php"]

# Validated categorical slots 1 and 2 (light surface), plus chart ink.
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = [
    ("eg2", "EmbeddingGemma 2 (text only, 271M)", "#2a78d6"),
    ("eg1", "EmbeddingGemma (308M)", "#eb6834"),
]
W, H = 1200, 700
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def scores(data, tasks):
    return [sum(data["tasks"][t][d]["ndcg@10"] for t in tasks) / len(tasks) for d in DIMS]


def nice_range(values, step):
    lo = (min(values) // step) * step
    hi = -(-max(values) // step) * step
    return lo - (step if max(values) - lo < step else 0), hi + (step if hi - max(values) < step / 2 else 0)


