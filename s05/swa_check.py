"""swa_check.py - three checks before any training: the window equal to the context is full
attention, the banded version equals the masked one, and the parameters did not move."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import attn, bench, data, swa

torch.manual_seed(0)
q, k, v = (torch.randn(2, 6, 256, 32) for _ in range(3))
full, _ = attn.attention(q, k, v)
print("window 256 == full attention:   ", torch.allclose(swa.sliding_attention(q, k, v, 256), full, atol=1e-6))
for w in (16, 64):
    a, b = swa.sliding_attention(q, k, v, w), swa.banded_attention(q, k, v, w)
    print(f"banded == masked, window {w:>3}:   ", torch.allclose(a, b, atol=1e-5),
          f"  max diff {(a - b).abs().max().item():.1e}")
_, vocab = data.load("train")
for arch in ("attn", "swa16", "swa64"):
    m = bench.build(arch, vocab)
    print(f"{arch:<6} {sum(p.numel() for p in m.parameters()):>10,} params")
