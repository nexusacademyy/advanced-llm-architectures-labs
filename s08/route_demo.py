"""route_demo.py - one fresh MoE layer routes six tokens: probabilities, the top 2, weights."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
from moe import MoE

torch.manual_seed(0)
layer = MoE(192)
x = torch.randn(6, 192)
with torch.no_grad():
    probs = torch.softmax(layer.router(x), dim=-1)
    w, idx = probs.topk(2, dim=-1)
    w = w / w.sum(-1, keepdim=True)
print("token  router probability for experts 0 to 7              top 2    weights")
for t in range(6):
    p = " ".join(f"{v:.3f}" for v in probs[t])
    print(f"  {t}    {p}    {idx[t, 0]}, {idx[t, 1]}    {w[t, 0]:.3f} + {w[t, 1]:.3f}")
print(f"each row sums to {probs.sum(-1).mean():.3f}; an even split would be {1 / 8:.3f} each")
