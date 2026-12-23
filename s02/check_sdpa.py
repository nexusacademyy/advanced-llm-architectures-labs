"""Is attention() right? Compare it with PyTorch's own scaled_dot_product_attention."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F
from attn import attention

torch.manual_seed(0)
print(f"torch {torch.__version__}   threads {torch.get_num_threads()}")
B, H, T, hd = 2, 6, 256, 32
q, k, v = (torch.randn(B, H, T, hd) for _ in range(3))
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
ours, w = attention(q, k, v)
print(f"shapes: q {tuple(q.shape)}  out {tuple(ours.shape)}  weights {tuple(w.shape)}")
print(f"causal    max |ours - sdpa| = {(ours - ref).abs().max().item():.2e}"
      f"   allclose(atol=1e-5): {torch.allclose(ours, ref, atol=1e-5)}")
bad, _ = attention(q, k, v, causal=False)
print(f"NO MASK   max |ours - sdpa| = {(bad - ref).abs().max().item():.2e}"
      f"   allclose(atol=1e-5): {torch.allclose(bad, ref, atol=1e-5)}")
print(f"weights above the diagonal: {w.triu(diagonal=1).abs().max().item()}"
      f"   rows sum to 1: {torch.allclose(w.sum(-1), torch.ones(B, H, T))}")
