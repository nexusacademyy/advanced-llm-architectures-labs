"""Why divide by sqrt(head_dim)? Watch the softmax with and without it."""
import math
import torch

torch.manual_seed(0)
T = 256
print("head_dim   scaled: std / max weight     unscaled: std / max weight")
for hd in (8, 32, 128):
    q, k = torch.randn(T, hd), torch.randn(T, hd)
    raw = q @ k.T
    row = []
    for s in (raw / math.sqrt(hd), raw):
        w = s.softmax(-1)
        row.append(f"{s.std().item():6.2f} / {w.max(-1).values.mean().item():.2f}")
    print(f"{hd:>8}   {row[0]:>22}     {row[1]:>24}")
print("max weight = the largest weight in a row, averaged over rows; 1.00 means one-hot")
