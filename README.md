# EmbeddingGemma 2 vs EmbeddingGemma: code search at 768, 512, 256 and 128 dimensions

A small, reproducible benchmark of Google's [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (released October 6, 2026) against the first [EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m), on natural-language code search, at every vector size the model supports. Speed and memory are measured on an ordinary desktop CPU.

## Method

- **Models:** `google/embeddinggemma-2` at revision `914f7f8`, loaded text only (`vision_config` and `audio_config` set to `None`, 271.0M parameters), and `unsloth/embeddinggemma-300m` at `bfa3c84`, a byte-identical copy of `google/embeddinggemma-300m` (every weight, tokenizer and config file has the same SHA-256), used because the Google repo needs a Hugging Face login.
- **Data:** [mteb/CodeSearchNetRetrieval](https://huggingface.co/datasets/mteb/CodeSearchNetRetrieval) test splits (1,000 docstring queries and 1,000 functions per language, with docstrings removed from the code) and [mteb/cosqa](https://huggingface.co/datasets/mteb/cosqa) test split (500 web queries, 20,604 functions).
- **Inputs:** identical for both models, using the prefixes from the EmbeddingGemma 2 model card: `task: code retrieval | query: {query}` and `title: none | text: {code}`. Max sequence length 1024.
- **Vector sizes:** each corpus is encoded once at 768 dimensions; 512, 256 and 128 keep the leading dimensions and re-normalize, which is what sentence-transformers' `truncate_dim` does.
- **Scoring:** cosine similarity over the full corpus, NDCG@10, MRR@10, Recall@1 and Recall@10.
- **Hardware:** to save time, most embeddings were computed on a GTX 1050 Ti (PyTorch 2.11.0+cu126); EmbeddingGemma 2's Python, JavaScript, Go, Ruby and Java embeddings were computed on the CPU. GPU and CPU vectors for the same inputs match (cosine similarity 1.000000, largest difference 2.7e-7).

## Limitations

- Both datasets are part of MTEB's code benchmark, which Google reports on, so this is an independent check on known benchmarks, not a test on unseen data.
- Text and code only. Images, video and audio are not tested.
- float32 on a desktop CPU. No quantization and no phone.
- CodeSearchNet queries are docstrings, which are easier than real searches; CosQA is closer to how people search.

## Run it

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt pillow torchvision

python bench.py quality --model eg2     # add --device cuda to use a GPU
python bench.py quality --model eg1
python bench.py speed --model eg2
python bench.py speed --model eg2-full
python bench.py speed --model eg1
python bench.py report                   # writes results/RESULTS.md
python chart.py                          # writes results/ndcg-vs-dims.png
```

Models and datasets download from Hugging Face on first use. Embeddings are cached in `cache/`, so a rerun only scores. EmbeddingGemma 2's processor needs Pillow and torchvision even when loaded text only.

Code: [Apache 2.0](LICENSE), the same license as EmbeddingGemma 2.
