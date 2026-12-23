"""Weight sharing: count how often the ONE composition runs, and where its gradient comes from."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F
import exprs, recursive

torch.manual_seed(0)
m = recursive.RvNN()
calls = []
m.W.register_forward_hook(lambda mod, i, o: calls.append(1))
_, _, deep = exprs.splits()
small, big = ("+", 2, 3), max(deep, key=exprs.size)
for t in (small, big):
    calls.clear()
    m.zero_grad()
    loss = F.cross_entropy(m.out(m.encode(t)).unsqueeze(0), torch.tensor([exprs.value(t)]))
    loss.backward()
    print(f"tree with {exprs.size(t):>3} nodes: W applied {len(calls):>3} times   "
          f"parameters {sum(p.numel() for p in m.parameters()):,}   W.grad norm {m.W.weight.grad.norm():.4f}")
print("\nthe same", tuple(m.W.weight.shape), "matrix at every inner node; its gradient is the SUM over them")
