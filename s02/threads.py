"""The same training step at 1, 2, 4 and 8 threads: 1 warm-up step excluded, median of 3."""
import os, sys, statistics, time
sys.path.insert(0, os.getcwd())
import torch
import data
from attn import TinyLM
from train import get_batch, SEED

ids, vocab = data.load("train")
print(f"logical CPUs {os.cpu_count()}   batch 32 x 256   median of 3 steps after 1 warm-up")
base = None
for n in (1, 2, 4, 8):
    torch.set_num_threads(n)
    torch.manual_seed(SEED)
    m = TinyLM(len(vocab))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(SEED)
    times = []
    for i in range(4):
        t = time.perf_counter()
        _, loss = m(*get_batch(ids, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t)
    s = statistics.median(times[1:])
    base = base or s
    print(f"threads {n}   {s:6.3f} s/step   {32 * 256 / s:>8,.0f} tok/s   speed-up x{base / s:4.2f}")
