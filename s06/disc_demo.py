"""disc_demo.py - what discretise() makes of a step size delta: how much of the state survives
one step (the decay) and how strongly the new input is written (the input weight)."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import ssm

A = -torch.linspace(1, 16, 12)                  # the layer's A at initialisation, one per head
print("A per head at init:", " ".join(f"{a:.1f}" for a in A.tolist()))
print(f"{'delta':>7}{'decay, A = -1':>16}{'decay, A = -16':>17}{'input weight':>15}")
for d in (0.01, 0.1, 0.5, 1.0, 3.0):
    delta = torch.full((1, 1, 2), d)
    log_decay, u = ssm.discretise(torch.ones(1, 1, 2, 1), delta, torch.tensor([-1.0, -16.0]))
    dec = torch.exp(log_decay)[0, 0]
    print(f"{d:>7.2f}{dec[0].item():>16.4f}{dec[1].item():>17.4f}{u[0, 0, 0, 0].item():>15.2f}")
