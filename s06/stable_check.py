"""stable_check.py - the log-space chunked scan against the sequential one: the same inputs as
naive_nan.py, every chunk size, outputs AND gradients (training needs both)."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import ssm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_nan import pieces

torch.manual_seed(0)
m = ssm.SelectiveSSM(192)
ld, u, Bm, Cm = (v.detach().requires_grad_() for v in pieces(m, torch.randn(4, 256, 192)))
ref = ssm.scan_sequential(ld, u, Bm, Cm)
g_ref = torch.autograd.grad(ref.square().sum(), (ld, u, Bm, Cm))
print(f"{'chunk':>6}{'max error':>12}{'max grad error':>16}{'NaN outputs':>13}")
for c in (8, 16, 32, 64, 128, 256):
    y = ssm.scan_chunked(ld, u, Bm, Cm, chunk=c)
    g = torch.autograd.grad(y.square().sum(), (ld, u, Bm, Cm))
    ge = max(((a - b).abs().max() / b.abs().max()).item() for a, b in zip(g, g_ref))
    print(f"{c:>6}{(y - ref).abs().max().item():>12.2e}{ge:>16.2e}{torch.isnan(y).sum().item():>13,}")
print(f"largest output value {ref.abs().max().item():.2f}   (gradient differences are relative)")
