"""moe_check.py - the budget of MoELM (total and active per token) and its causal check."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import data
from attn import TinyLM
from moe import MoELM

_, vocab = data.load("train")
torch.manual_seed(0)
attn, moe = TinyLM(len(vocab)), MoELM(len(vocab))
count = lambda m: sum(p.numel() for p in m.parameters())
per_expert = count(moe.blocks[0].moe.experts[0])
idle = len(moe.blocks) * (8 - 2) * per_expert                 # experts a token never touches
print(f"attn  TinyLM  {count(attn):>10,} params")
print(f"moe   MoELM   {count(moe):>10,} params   {count(moe) / count(attn):.1f}x the baseline")
print(f"one expert    {per_expert:>10,} params   x 8 experts x 4 layers")
print(f"active per token {count(moe) - idle:>7,} params   {100 * (count(moe) - idle) / count(attn) - 100:+.1f} % against attn")
moe.eval()
x = torch.randint(len(vocab), (1, 256))
y = x.clone()
y[0, 120] = (y[0, 120] + 1) % len(vocab)
with torch.no_grad():
    d = (moe(x)[0] - moe(y)[0]).abs().amax(-1)[0]
print(f"change position 120: max change before it {d[:120].max():.1e}, at it {d[120]:.2f}   causal: {bool(d[:120].max() == 0)}")
