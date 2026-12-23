"""lin_check.py - the parallel and the recurrent form give the same output, and what the
recurrent form has to keep: a fixed state, against a KV cache that grows with the text."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import linear_attn as la

torch.manual_seed(0)
q, k, v = (torch.randn(2, 6, 256, 32) for _ in range(3))
p = la.linear_parallel(q, k, v)
r, S, z = la.linear_recurrent(q, k, v)
print("parallel == recurrent:", torch.allclose(p, r, atol=1e-4), f"  max diff {(p - r).abs().max().item():.1e}")
print("state S per head:", tuple(S.shape[-2:]), "  normaliser z per head:", tuple(z.shape[-1:]))
print()
L, H, HD, BYTES = 4, 6, 32, 4
state = L * H * (HD * HD + HD) * BYTES
print(f"our model: {L} layers x {H} heads x head size {HD}, float32")
print(f"{'tokens':>8} {'KV cache (softmax)':>20} {'state (linear)':>16}")
for t in (256, 4096, 65536):
    kv = 2 * L * H * HD * t * BYTES
    print(f"{t:>8,} {kv:>14,} bytes {state:>10,} bytes")
