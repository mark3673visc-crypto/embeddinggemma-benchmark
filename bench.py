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

