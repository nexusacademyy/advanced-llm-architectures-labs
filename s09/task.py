"""task.py - what one associative-recall sequence looks like."""
import sys, torch
sys.path.insert(0, ".")
from memory import batch

k, v, q, y = batch(3, torch.Generator().manual_seed(1337))
for i in range(3):
    pairs = "  ".join(f"k{a}:v{b}" for a, b in zip(k[i].tolist(), v[i].tolist()))
    print(f"{pairs}   ask k{q[i].item()}  -> v{y[i].item()}")
