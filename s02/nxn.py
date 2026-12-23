"""What does writing the T x T matrix out in full cost? Arithmetic, then one real tensor."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
from attn import attention

B, H, hd, fp32 = 32, 6, 32, 4
print(f"attention weights per layer = B x H x T x T x 4 bytes   (B={B}, H={H}, fp32)")
for T in (256, 1024, 4096, 16384):
    print(f"  T = {T:>6,}   {B * H * T * T * fp32 / 2 ** 20:>12,.0f} MiB")
T = 1024
q = k = v = torch.randn(1, H, T, hd)
_, w = attention(q, k, v)
print(f"real tensor, B=1 T={T}: {tuple(w.shape)}  {w.numel() * w.element_size() / 2 ** 20:.0f} MiB"
      f"   formula: {H * T * T * fp32 / 2 ** 20:.0f} MiB")
print("four times the length -> sixteen times the memory: quadratic in T")
