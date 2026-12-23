"""capstone/quality.py - val bits per character of all nine checkpoints, by metrics.py.
bench.checkpoint() refuses any checkpoint off the shared budget or corpus before scoring it."""
import sys, time
sys.path.insert(0, ".")
import torch
import data, metrics
from bench import checkpoint
from candidates import CANDIDATES
from inventory import SEEDS, path

torch.set_num_threads(8)
_, vocab = data.load("train")
rows = []
t0 = time.perf_counter()
for a in CANDIDATES:
    bpc = []
    for s in SEEDS:
        bpc.append(metrics.report(metrics.val_nats(checkpoint(a, path(a, s), vocab)))["bpc"])
        print(f"  scored {path(a, s):<26} {bpc[-1]:.3f} bits/char", flush=True)
    rows.append(f"{a:<8} " + "  ".join(f"{b:.3f}" for b in bpc)
                + f"   {sum(bpc) / 3:.3f}   {min(bpc):.3f}-{max(bpc):.3f}")
head = f"{'arch':<8} {'s1337':>5}  {'s1':>5}  {'s2':>5}   {'mean':>5}   range"
out = "\n".join([head] + rows)
open("capstone/quality.txt", "w").write(out + "\n")
print()
print(out)
print(f"scored 9 checkpoints x 262,144 val chars in {time.perf_counter() - t0:.0f} s, 8 threads")
