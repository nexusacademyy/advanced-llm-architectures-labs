"""gr_same.py - does a token go to the same experts every time it appears? For the most frequent tokens
in 2,048 validation tokens, the average overlap of their expert sets, per layer. Loads no model."""
import itertools
from gr_common import ROUTES, tokenizer
import torch

r = torch.load(ROUTES)
tok = tokenizer()
ids, idx = r["val_ids"], r["val_idx"].long()
top = torch.bincount(ids).argsort(descending=True)[:6]
print("same token, different place in the text: experts shared between two occurrences, out of 8")
print(f"{'token':>9}  times" + "".join(f"  L{L:<3}" for L in (1, 2, 6, 12, 18, 24)))
for t in top.tolist():
    pos = (ids == t).nonzero().flatten()[:40].tolist()
    cells = []
    for L in (1, 2, 6, 12, 18, 24):
        sets = [set(idx[L - 1, p].tolist()) for p in pos]
        pairs = list(itertools.combinations(sets, 2))
        cells.append(sum(len(a & b) for a, b in pairs) / len(pairs))
    print(f"{repr(tok.decode([t])):>9}  {int((ids == t).sum()):>5}" + "".join(f"  {c:4.1f}" for c in cells))
g = torch.Generator().manual_seed(0)
cells = []
for L in (1, 2, 6, 12, 18, 24):
    a, b = torch.randint(0, len(ids), (2, 400), generator=g)
    cells.append(sum(len(set(idx[L - 1, i].tolist()) & set(idx[L - 1, j].tolist())) for i, j in zip(a, b)) / 400)
print(f"{'any two':>9}  {'':>5}" + "".join(f"  {c:4.1f}" for c in cells) + "   <- random pairs of tokens")
