"""combine_check.py - moe.py's sparse loop against the dense definition of the same layer:
y = sum over ALL 8 experts of g_e(x) * expert_e(x), with g zero outside each token's top 2."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
from moe import MoE

torch.manual_seed(0)
layer = MoE(192)
x = torch.randn(2, 64, 192)
with torch.no_grad():
    y = layer(x).reshape(-1, 192)
    flat = x.reshape(-1, 192)
    probs = torch.softmax(layer.router(flat), dim=-1)
    w, idx = probs.topk(2, dim=-1)
    g = torch.zeros_like(probs).scatter(1, idx, w / w.sum(-1, keepdim=True))
    dense = sum(g[:, e:e + 1] * layer.experts[e](flat) for e in range(8))
n = len(flat)
print(f"tokens {n}   experts 8   top 2   zero gates per token {int((g[0] == 0).sum())}")
print(f"expert calls   sparse loop {2 * n:,} token-expert pairs   dense definition {8 * n:,}")
print(f"max |sparse - dense| = {(y - dense).abs().max():.1e}")
print("tokens per expert   " + " ".join(str(int(c)) for c in torch.bincount(idx.flatten(), minlength=8)))
print(f"balance loss N * sum(f * P) = {layer.aux:.3f}   (1.000 = perfectly even)")
