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


def panel(x0, y0, w, h, title, note, lines, step):
    """One small multiple: lines is [(label, color, [score per dim])]."""
    lo, hi = nice_range([v for _, _, vals in lines for v in vals], step)
    left, right, top, bottom = 56, 110, 70, 46
    inset = 64  # room between the y-axis numbers and the first point, for its value label
    pw, ph = w - left - right, h - top - bottom
    px = lambda i: x0 + left + inset + (pw - inset) * i / (len(DIMS) - 1)  # noqa: E731
    py = lambda v: y0 + top + ph * (hi - v) / (hi - lo)  # noqa: E731
    out = [
        f'<text x="{x0}" y="{y0 + 22}" font-size="22" font-weight="600" fill="{INK}">{title}</text>',
        f'<text x="{x0}" y="{y0 + 48}" font-size="17" fill="{INK_2}">{note}</text>',
    ]
    tick = lo
    while tick <= hi + 1e-9:
        y = py(tick)
        out.append(f'<line x1="{x0 + left}" x2="{x0 + left + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(
            f'<text x="{x0 + left - 12}" y="{y + 6:.1f}" font-size="16" fill="{MUTED}" text-anchor="end" '
            f'style="font-variant-numeric: tabular-nums">{tick:g}</text>'
        )
        tick += step
    out.append(f'<line x1="{x0 + left}" x2="{x0 + left + pw}" y1="{py(lo):.1f}" y2="{py(lo):.1f}" stroke="{AXIS}" stroke-width="1"/>')
    for i, d in enumerate(DIMS):
        out.append(f'<text x="{px(i):.1f}" y="{y0 + h - 14}" font-size="16" fill="{MUTED}" text-anchor="middle">{d}</text>')
    for _, color, vals in lines:
        path = " ".join(f"{'M' if i == 0 else 'L'}{px(i):.1f},{py(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for i, v in enumerate(vals):
            out.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
    # Direct labels at both ends; nudge apart when the two series end close together.
    for end, anchor, dx in ((0, "end", -12), (len(DIMS) - 1, "start", 12)):
        ys = sorted(((py(vals[end]), vals[end]) for _, _, vals in lines))
        if len(ys) == 2 and ys[1][0] - ys[0][0] < 22:
            mid = (ys[0][0] + ys[1][0]) / 2
            ys = [(mid - 11, ys[0][1]), (mid + 11, ys[1][1])]
        for y, v in ys:
            out.append(
                f'<text x="{px(end) + dx:.1f}" y="{y + 6:.1f}" font-size="17" font-weight="600" fill="{INK}" '
                f'text-anchor="{anchor}">{v:.1f}</text>'
            )
    return out


