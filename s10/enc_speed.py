"""enc_speed.py - encoding speed of both models on the same 200 chunks: warm-up, then 3 repeats."""
import json, os, statistics, time
os.environ["HF_HUB_OFFLINE"] = "1"
import sys; sys.path.insert(0, "rag")
import torch
from embed import MODELS, CHUNKS, load, encode

torch.set_num_threads(8)
chunks = [json.loads(l) for l in open(CHUNKS)][:200]
print(f"torch {torch.__version__}   threads {torch.get_num_threads()}   200 chunks, batch 32\n")
print(f"{'model':<40}{'chunks/s (3 repeats)':>24}{'median':>9}")
for key, mid in MODELS.items():
    m = load(key)
    encode(m, chunks[:32])                                  # warm-up, not timed
    rates = []
    for _ in range(3):
        t = time.perf_counter()
        encode(m, chunks)
        rates.append(len(chunks) / (time.perf_counter() - t))
    print(f"{mid:<40}{'  '.join(f'{r:6.1f}' for r in rates):>24}{statistics.median(rates):>9.1f}")
