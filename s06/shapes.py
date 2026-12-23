"""shapes.py - one SelectiveSSM layer on a training batch: the shape at every stage, and the
size of the state it carries from one token to the next."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F
import ssm

torch.manual_seed(0)
m = ssm.SelectiveSSM(192)
x = torch.randn(32, 256, 192)
b, t, _ = x.shape
xs, z = m.in_proj(x).chunk(2, dim=-1)
Bm, Cm, dt = m.x_proj(xs).split([m.n, m.n, m.h], dim=-1)
show = [("input x", x), ("x branch after in_proj", xs), ("gate branch z", z),
        ("x split into heads", xs.view(b, t, m.h, m.p)), ("B (per token)", Bm),
        ("C (per token)", Cm), ("delta (per token, per head)", dt)]
for name, v in show:
    print(f"{name:<30}{str(tuple(v.shape)):>20}")
st = m.h * m.p * m.n
print(f"{'state per sequence':<30}{str((m.h, m.p, m.n)):>20}   {st:,} floats = {4 * st:,} bytes")
print(f"layer parameters: {sum(p.numel() for p in m.parameters()):,}")
