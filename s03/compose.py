"""One tree, encoded step by step: every composition printed as it happens."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import exprs, recursive

torch.manual_seed(0)
m = recursive.RvNN()
t = ("-", ("+", 9, 4), ("+", 7, 3))
print("tree", exprs.show(t), "  value", exprs.value(t), "\n")


def enc(t, pad=""):
    if isinstance(t, int):
        h = m.leaf(torch.tensor(t))
        print(f"{pad}leaf {t}                  -> h {tuple(h.shape)}  first 3 {[round(x, 3) for x in h[:3].tolist()]}")
        return h
    hl, hr = enc(t[1], pad + "  "), enc(t[2], pad + "  ")
    h = m.compose(hl, hr, torch.tensor("+-".index(t[0])))
    print(f"{pad}compose {exprs.show(t):<13} -> h {tuple(h.shape)}  first 3 "
          f"{[round(x, 3) for x in h[:3].tolist()]}")
    return h


with torch.no_grad():
    h = enc(t)
    print("\nencode() gives the same root vector:", torch.equal(h, m.encode(t)))
print()
for n, p in m.named_parameters():
    print(f"{n:<12}{str(tuple(p.shape)):<12}{p.numel():>6,}")
print(f"{"TOTAL":<24}{sum(p.numel() for p in m.parameters()):>6,}")
