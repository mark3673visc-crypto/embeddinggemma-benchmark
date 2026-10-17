"""EmbeddingGemma 2 vs EmbeddingGemma on code search, at 768, 512, 256 and 128 dimensions.

    python bench.py quality --model eg1          # retrieval quality (embeddings are cached in cache/)
    python bench.py quality --model eg2
    python bench.py speed --model eg2            # RAM, query latency and throughput on this machine
    python bench.py speed --model eg2-full
    python bench.py speed --model eg1
    python bench.py report                       # writes results/RESULTS.md

Both models get the same inputs, using the prefixes from the EmbeddingGemma 2 model card:
queries "task: code retrieval | query: {query}", documents "title: none | text: {code}".
Each corpus is encoded once at 768 dimensions. Shorter sizes keep the leading dimensions and
re-normalize, which is what sentence-transformers' truncate_dim does.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"

MODELS = {
    # Byte-identical copy of google/embeddinggemma-300m (same SHA-256 for every weight file),
    # which needs a Hugging Face login to download.
    "eg1": {
        "id": "unsloth/embeddinggemma-300m",
        "revision": "bfa3c846ac738e62aa61806ef9112d34acb1dc5a",
        "dir": "embeddinggemma-300m",
        "label": "EmbeddingGemma (300M)",
        "kwargs": {},
    },
    "eg2": {
        "id": "google/embeddinggemma-2",
        "revision": "914f7f89142e33e77833254d9c9b90c3cef7303b",
        "dir": "embeddinggemma-2",
        "label": "EmbeddingGemma 2, text only (270M)",
        "kwargs": {"config_kwargs": {"vision_config": None, "audio_config": None}},
    },
    "eg2-full": {
        "id": "google/embeddinggemma-2",
        "revision": "914f7f89142e33e77833254d9c9b90c3cef7303b",
        "dir": "embeddinggemma-2",
        "label": "EmbeddingGemma 2, all encoders (740M)",
        "kwargs": {},
    },
}

QUERY_PREFIX = "task: code retrieval | query: "
DOC_PREFIX = "title: none | text: "
DIMS = [768, 512, 256, 128]
CSN_LANGS = ["python", "javascript", "go", "ruby", "java", "php"]
TASKS = [f"csn-{lang}" for lang in CSN_LANGS] + ["cosqa"]
MAX_SEQ_LENGTH = 1024


# ---------- data ----------


