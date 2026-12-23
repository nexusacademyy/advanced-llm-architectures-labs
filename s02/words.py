"""How real is the text? For each temperature: 600 sampled characters, the share of their
words that occur anywhere in the TRAINING split, and the share of word triples that are new
(1.00 = never repeats itself). Same seed, same prompt, same checkpoint."""
import os, re, sys
sys.path.insert(0, os.getcwd())
import torch
import bench, data
from sample import generate

ids, vocab = data.load("train")
known = set(re.findall(r"[a-z]+", "".join(vocab[i] for i in ids).lower()))
model = bench.checkpoint("attn", "checkpoints/attn.pt", vocab)
print(f"distinct words in train split: {len(known):,}")
print(f"{'temp':>6} {'top-k':>6} {'words':>6} {'real words':>11} {'distinct triples':>17}")
for temp, topk in ((0, 0), (0.5, 0), (1.0, 0), (1.0, 10), (1.5, 0)):
    w = re.findall(r"[a-z]+", generate(model, vocab, "Once upon a time", 600, temp, topk).lower())
    tri = list(zip(w, w[1:], w[2:]))
    real = sum(x in known for x in w) / len(w)
    print(f"{temp:>6} {topk or 'off':>6} {len(w):>6} {real:>11.2f} {len(set(tri)) / len(tri):>17.2f}")
