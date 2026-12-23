"""recall_params.py - the two recall models: parameters, and what each carries forward."""
import os, sys
sys.path.insert(0, os.getcwd())             # archlab's recall.py, not this folder's
import recall

for arch in ("attn", "ssm"):
    m = recall.build(arch, 16)
    print(f"{arch:<5} {type(m).__name__:<8} {sum(p.numel() for p in m.parameters()):>8,} params   "
          f"{len(m.blocks)} layers   width 64")
s = recall.build("ssm", 16).blocks[0].ssm
print(f"ssm state per layer: {s.h} heads x {s.p} x {s.n} = {s.h * s.p * s.n:,} floats, any length")
for n in (4, 8, 16):
    t = 4 * n
    print(f"attn keys+values at {n:>2} pairs ({t:>2} tokens): 2 x {t} x 64 = {2 * t * 64:>5,} floats per layer")
