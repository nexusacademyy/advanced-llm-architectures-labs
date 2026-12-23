"""Where does one training step's time go? torch.profiler over 3 steps, after 3 warm-up steps."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
from torch.profiler import profile, ProfilerActivity
import data
from attn import TinyLM
from train import get_batch, SEED

torch.manual_seed(SEED)
ids, vocab = data.load("train")
m = TinyLM(len(vocab))
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(SEED)


def step():
    _, loss = m(*get_batch(ids, g))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


for _ in range(3):
    step()
err = os.dup(2)
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)    # the profiler prints start/stop lines to stderr
with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(3):
        step()
os.dup2(err, 2)
ev = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)
total = sum(e.self_cpu_time_total for e in ev)
print(f"threads {torch.get_num_threads()}   3 profiled steps   self CPU total {total / 1e6:.2f} s")
print(f"{'operator':<44}{'calls':>7}{'self CPU s':>12}{'share':>8}")
for e in ev[:12]:
    name = e.key.replace("autograd::engine::evaluate_function: ", "backward of ")
    print(f"{name[:43]:<44}{e.count:>7}{e.self_cpu_time_total / 1e6:>12.3f}"
          f"{100 * e.self_cpu_time_total / total:>7.1f}%")
mm = sum(e.self_cpu_time_total for e in ev if e.key in ("aten::mm", "aten::bmm", "aten::addmm"))
print(f"{'all matrix multiplies (mm, bmm, addmm)':<63}{100 * mm / total:>7.1f}%")
