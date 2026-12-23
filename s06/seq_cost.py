"""seq_cost.py - the sequential scan's price: ONE layer, a training batch of 32, forward and
backward, median of 3 after one warm-up, at three sequence lengths. 8 threads."""
import os, sys, statistics, time
sys.path.insert(0, os.getcwd())
import torch
import ssm

torch.set_num_threads(8)
torch.manual_seed(0)
m = ssm.SelectiveSSM(192)
print(f"torch {torch.__version__}   threads {torch.get_num_threads()}   one layer, batch 32")
print(f"{'T':>5}{'fwd+bwd s':>12}{'python steps':>14}")
for T in (64, 128, 256):
    x = torch.randn(32, T, 192)

    def one():
        t = time.perf_counter()
        m(x).sum().backward()
        return time.perf_counter() - t
    one()
    s = statistics.median(one() for _ in range(3))
    print(f"{T:>5}{s:>12.3f}{T:>14}")
