"""Follow one batch through CausalSelfAttention and print every shape on the way."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
from attn import CausalSelfAttention, attention

torch.manual_seed(0)
m = CausalSelfAttention(d=192, n_head=6)
x = torch.randn(2, 256, 192)
B, T, D = x.shape
print(f"x                    {tuple(x.shape)}   batch, positions, model width")
qkv = m.qkv(x)
print(f"qkv = Linear(x)      {tuple(qkv.shape)}   three projections in one matmul")
q, k, v = qkv.split(D, dim=2)
q, k, v = (t.view(B, T, 6, 32).transpose(1, 2) for t in (q, k, v))
print(f"q, k, v per head     {tuple(q.shape)}   6 heads of 32 dimensions")
y, w = attention(q, k, v)
print(f"weights w            {tuple(w.shape)}   one T x T matrix per head")
print(f"w @ v                {tuple(y.shape)}")
out = m(x)
print(f"heads joined, proj   {tuple(out.shape)}   same shape as the input")
print(f"parameters           {sum(p.numel() for p in m.parameters()):,}")
