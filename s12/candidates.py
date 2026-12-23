"""capstone/candidates.py - the three candidates, built by bench.py's own registry."""
import sys
sys.path.insert(0, ".")
import data
from bench import ARCHS, build

CANDIDATES = ["attn", "swa16", "hybrid"]
TOLERANCE = 0.01                                   # params within 1 % of the baseline

if __name__ == "__main__":
    _, vocab = data.load("train")
    base, worst = None, 0.0
    print(f"{'candidate':<10} {'class':<18} {'params':>10}  vs attn")
    for a in CANDIDATES:
        n = sum(p.numel() for p in build(a, vocab).parameters())
        base = base or n
        worst = max(worst, abs(n - base) / base)
        print(f"{a:<10} {ARCHS[a]:<18} {n:>10,}  {100 * (n - base) / base:+.2f} %")
    print(f"largest difference {100 * worst:.2f} %  tolerance {100 * TOLERANCE:.0f} %  ->  "
          + ("comparable" if worst <= TOLERANCE else "NOT comparable"))
