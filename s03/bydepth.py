"""Accuracy by tree depth for both trained networks: depths 2-5 were trained, 6-8 never seen."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import exprs, recursive
from train_tree import accuracy

torch.set_num_threads(1)
_, val, deep = exprs.splits()
print(f"{'depth':<14}" + "".join(f"{k:>6}" for k in range(2, 9)) + "   all val   all deep")
for name, cls, d in (("Tree-LSTM", recursive.TreeLSTM, 64), ("RvNN d=168", recursive.RvNN, 168),
                     ("RvNN d=64", recursive.RvNN, 64)):
    m = cls(d=d)
    m.load_state_dict(torch.load(f"checkpoints/{cls.__name__}-d{d}.pt")["model"])
    av, bv = accuracy(m, val)
    ad, bd = accuracy(m, deep)
    by = {**bv, **bd}
    print(f"{name:<14}" + "".join(f"{by[k]:>6.2f}" for k in range(2, 9)) + f"   {av:>7.3f}   {ad:>8.3f}")
