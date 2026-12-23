"""show_task.py - one MQAR sequence with 4 pairs, written out token by token."""
import os, sys
sys.path.insert(0, os.getcwd())             # archlab's recall.py, not this folder's
import torch
import recall

x, y = recall.batch(4, 1, torch.Generator().manual_seed(7))
name = lambda t: f"k{t:02d}" if t < recall.K else f"v{t - recall.K:02d}"
print("tokens  ", len(x[0]), "=", "4 pairs x 2 + 4 queries x 2")
print("pairs   ", "  ".join(f"{name(a)} {name(b)}" for a, b in zip(x[0, :8:2], x[0, 1:8:2])))
print("queries ", "  ".join(f"{name(a)} {name(b)}" for a, b in zip(x[0, 8::2], x[0, 9::2])))
print("targets ", " ".join("  .  " if t == -100 else name(t) for t in y[0].tolist()))
print("scored  ", int((y != -100).sum()), "positions of", y.numel(),
      "- only where a query key has just been read")
