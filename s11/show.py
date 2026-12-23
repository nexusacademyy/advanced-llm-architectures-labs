"""show.py - one sequence of each probe, written out; '.' marks a position that is not scored."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import probes

name = {"selcopy": lambda t: "_" if t == probes.NOISE else "M" if t == probes.MARK else f"{t:x}",
        "induction": lambda t: f"{t:x}"}
for task in ("selcopy", "induction"):
    x, y = probes.TASKS[task][0](1, torch.Generator().manual_seed(3))
    print(f"{task}  {x.shape[1]} tokens, {int((y != -100).sum())} scored")
    print("  input  ", "".join(name[task](t) for t in x[0].tolist()))
    print("  target ", "".join("." if t == -100 else name[task](t) for t in y[0].tolist()))
