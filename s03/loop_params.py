"""The baseline and the looped model at equal parameters: where the parameters go, and
how much matrix work each token costs (weights only, attention scores left out)."""
import os, sys
sys.path.insert(0, os.getcwd())
from attn import TinyLM
from looped import LoopedLM

n = lambda m: sum(p.numel() for p in m.parameters())
a, l = TinyLM(76), LoopedLM(76)
print(f"{'':<10}{'width':>6}{'blocks':>8}{'applied':>9}{'block params':>14}{'total':>12}")
for name, m, d, blocks, per in (("attn", a, 192, 4, n(a.blocks[0])), ("looped", l, 376, 1, n(l.block))):
    print(f"{name:<10}{d:>6}{blocks:>8}{4:>9}{blocks * per:>14,}{n(m):>12,}")
print(f"\nlooped / attn parameters: {n(l) / n(a):.4f}   ({(n(l) - n(a)) / n(a):+.2%})")
ma = 4 * 12 * 192 ** 2
ml = 4 * 12 * 376 ** 2
print(f"multiply-adds per token in the blocks: attn {ma / 1e6:.2f}M   looped {ml / 1e6:.2f}M   "
      f"= {ml / ma:.2f} x")
