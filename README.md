# EmbeddingGemma 2 vs EmbeddingGemma: code search at 768, 512, 256 and 128 dimensions

A small, reproducible benchmark of Google's [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (released October 6, 2026) against the first [EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m), on natural-language code search, at every vector size the model supports. Speed and memory are measured on an ordinary desktop CPU.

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
