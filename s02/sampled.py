"""Why the bench uses a FIXED slice: the train.py log's quick estimate (8 random val batches)
under three different seeds, next to the fixed-slice number."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import data, metrics
from attn import TinyLM
from train import get_batch

ck = torch.load("checkpoints/attn.pt")
m = TinyLM(len(ck["vocab"])).eval()
m.load_state_dict(ck["model"])
val, _ = data.load("val")
with torch.no_grad():
    for seed in (0, 1, 2):
        g = torch.Generator().manual_seed(seed)
        nats = sum(m(*get_batch(val, g))[1].item() for _ in range(8)) / 8
        print(f"8 random batches, seed {seed}:  {nats / metrics.LN2:.4f} bits/char")
print(f"fixed slice, {metrics.EVAL_CHARS:,} chars:   {metrics.val_nats(m) / metrics.LN2:.4f} bits/char")
