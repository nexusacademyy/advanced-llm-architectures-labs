"""scan_demo.py - one head, one channel, one state, B = C = 1, A = -1: a single input of 1.0
at step 0, then zeros. The output is what the state still remembers of that input."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import ssm

T = 10
x = torch.zeros(1, T, 1, 1)
x[0, 0] = 1.0
one = torch.ones(1, T, 1)
A = torch.tensor([-1.0])
cases = {"delta 0.1 everywhere": torch.full((1, T, 1), 0.1),
         "delta 1.0 everywhere": torch.full((1, T, 1), 1.0),
         "delta 0.1, but 5.0 at step 5": torch.full((1, T, 1), 0.1)}
cases["delta 0.1, but 5.0 at step 5"][0, 5] = 5.0
print(f"{'step':<31}" + "".join(f"{i:>6}" for i in range(T)))
for name, delta in cases.items():
    log_decay, u = ssm.discretise(x, delta, A)
    y = ssm.scan_sequential(log_decay, u, one, one)[0, :, 0, 0]
    print(f"{name:<31}" + "".join(f"{v:>6.3f}" for v in y.tolist()))
