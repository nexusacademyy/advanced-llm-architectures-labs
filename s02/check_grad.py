"""Training needs gradients, not just outputs. Do ours match SDPA's through the backward pass?"""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F
from attn import attention

torch.manual_seed(0)
B, H, T, hd = 2, 6, 256, 32
base = [torch.randn(B, H, T, hd) for _ in range(3)]
g = torch.randn(B, H, T, hd)                        # the same upstream gradient for both
grads = {}
for name in ("ours", "sdpa"):
    q, k, v = (t.clone().requires_grad_() for t in base)
    out = attention(q, k, v)[0] if name == "ours" else \
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out.backward(g)
    grads[name] = (q.grad, k.grad, v.grad)
for i, n in enumerate("qkv"):
    d = (grads["ours"][i] - grads["sdpa"][i]).abs().max().item()
    print(f"d loss / d {n}   max |ours - sdpa| = {d:.2e}   "
          f"allclose(atol=1e-4): {torch.allclose(grads['ours'][i], grads['sdpa'][i], atol=1e-4)}")
