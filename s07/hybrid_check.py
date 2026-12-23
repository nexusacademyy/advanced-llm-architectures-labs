"""hybrid_check.py - the hybrid against the budget, and proof that it never looks ahead."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import bench, data

_, vocab = data.load("train")
base = sum(p.numel() for p in bench.build("attn", vocab).parameters())
for arch in ("attn", "ssm", "hybrid"):
    m = bench.build(arch, vocab)
    n = sum(p.numel() for p in m.parameters())
    print(f"{arch:<7}{type(m).__name__:<9}{n:>11,} params   {100 * (n / base - 1):+.1f} % against attn")
m = bench.build("hybrid", vocab).eval()
print("layout", " ".join(type(b).__name__ for b in m.blocks))
torch.manual_seed(0)
x = torch.randint(len(vocab), (1, 200))
x2 = x.clone()
x2[0, 120] = (x2[0, 120] + 1) % len(vocab)
with torch.no_grad():
    d = (m(x)[0] - m(x2)[0]).abs().amax(-1)[0]
print(f"change one input at position 120: max change before it {d[:120].max():.1f}, at it {d[120]:.2f}")
print("causal:", bool(d[:120].max() == 0))
