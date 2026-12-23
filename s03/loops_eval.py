"""Trained with 4 loops. What happens if you run the same weights 1 to 8 times at test time?
Scored on the first 65,536 val characters (a quarter of the bench slice, for time)."""
import os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import data, metrics
from looped import LoopedLM

_, vocab = data.load("train")
m = LoopedLM(len(vocab))
m.load_state_dict(torch.load("checkpoints/looped.pt")["model"])
print(f"threads {torch.get_num_threads()}   trained with n_loop = 4\n")
print(f"{'loops':>6}{'bits/char':>11}{'seconds':>9}")
for k in (1, 2, 3, 4, 5, 6, 8):
    m.n_loop = k
    t = time.perf_counter()
    bpc = metrics.report(metrics.val_nats(m, n_chars=65536))["bpc"]
    print(f"{k:>6}{bpc:>11.4f}{time.perf_counter() - t:>9.1f}")
