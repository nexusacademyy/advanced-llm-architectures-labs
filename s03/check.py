"""Ask both trained tree networks for answers, and check each one against exprs.value."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import exprs, recursive

models = {}
for name, cls, d in (("Tree-LSTM", recursive.TreeLSTM, 64), ("RvNN d=168", recursive.RvNN, 168)):
    ck = torch.load(f"checkpoints/{cls.__name__}-d{d}.pt")
    models[name] = cls(d=d)
    models[name].load_state_dict(ck["model"])
_, _, deep = exprs.splits()
trees = [("+", 7, 5), ("-", ("+", 9, 8), ("-", 3, 6)), ("-", ("-", ("-", 1, 2), 3), ("+", 4, ("+", 5, 6))),
         deep[0], deep[1]]
print(f"{'expression':<44}{'true':>5}{'Tree-LSTM':>11}{'RvNN d=168':>12}")
with torch.no_grad():
    for t in trees:
        s = exprs.show(t)
        s = s if len(s) <= 42 else s[:37] + "...  "
        row = f"{s:<44}{exprs.value(t):>5}"
        for name, m in models.items():
            p = m.forward_batch(recursive.flatten([t])).argmax(-1).item()
            row += f"{p:>7} {'ok ' if p == exprs.value(t) else 'NO '}"
        print(row + f"  depth {exprs.depth(t)}")
