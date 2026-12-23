"""bydist.py - loss by position inside the 256-character window: how much does seeing
further back help? First 65,536 val characters, windows of 256, the trained checkpoints."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F
import bench, data

N, T = 1 << 16, 256
BUCKETS = [(0, 16), (16, 64), (64, 128), (128, 256)]
ids = torch.from_numpy(data.load("val")[0][:N + 1].astype("int64"))
_, vocab = data.load("train")
x = ids[:N].view(-1, T)
y = ids[1:N + 1].view(-1, T)
print(f"mean loss in bits per char, by position in the window ({N:,} val chars)")
print(f"{'model':<7}" + "".join(f"{f'pos {a}-{b - 1}':>13}" for a, b in BUCKETS))
for arch in ("swa16", "swa64", "attn"):
    m = bench.checkpoint(arch, f"checkpoints/{arch}.pt", vocab).eval()
    with torch.no_grad():
        nll = torch.cat([F.cross_entropy(m(xb)[0].transpose(1, 2), yb, reduction="none")
                         for xb, yb in zip(x.split(64), y.split(64))])
    bits = nll.mean(0) / torch.log(torch.tensor(2.0))
    print(f"{arch:<7}" + "".join(f"{bits[a:b].mean().item():>13.3f}" for a, b in BUCKETS))
