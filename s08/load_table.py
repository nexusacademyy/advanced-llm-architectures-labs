"""load_table.py - each trained MoE checkpoint routes the same validation text; this prints
every expert's share of the top-2 picks, per layer. An even split is 12.5 % each."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import data
from bench import build

N, T = 64, 256                                   # the first 16,384 validation characters
_, vocab = data.load("train")
val = torch.from_numpy(data.load("val")[0][:N * T].astype("int64")).view(N, T)
print(f"share of top-2 picks per expert, {N * T:,} validation characters (even = 12.5 %)")
print("model          layer" + "".join(f"   e{e}" for e in range(8)) + "   busiest  idle")
for arch in sys.argv[1:]:
    ck = torch.load(f"checkpoints/{arch}.pt")
    m = build(arch, vocab)
    m.load_state_dict(ck["model"])
    m.eval()
    for b in m.blocks:
        b.moe.picks.zero_()
    with torch.no_grad():
        m(val)
    for i, b in enumerate(m.blocks, 1):
        s = 100 * b.moe.picks / b.moe.picks.sum()
        row = "".join(f"{v:5.1f}" for v in s)
        print(f"{arch:<14} {i:>3}  {row}    {s.max() / 12.5:4.2f}x  {int((s < 1).sum()):>3}")
    print(f"{'':14} trained {ck['steps']} steps")
