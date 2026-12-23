"""scan_speed.py - sequential against chunked (chunk 32): ONE layer, batch 32, forward and
backward, median of 3 after one warm-up, as the sequence grows. 8 threads."""
import os, sys, statistics, time
sys.path.insert(0, os.getcwd())
import torch
import ssm

torch.set_num_threads(8)
torch.manual_seed(0)
m = ssm.SelectiveSSM(192)
x_all = torch.randn(32, 512, 192)


def secs(scan, T, reps=3):
    m.scan, x = scan, x_all[:, :T]

    def one():
        t = time.perf_counter()
        m(x).sum().backward()
        return time.perf_counter() - t
    one()
    return statistics.median(one() for _ in range(reps))


print(f"torch {torch.__version__}   threads {torch.get_num_threads()}   one layer, batch 32, "
      f"forward + backward")
print(f"{'T':>5}{'sequential s':>14}{'chunked s':>11}{'chunked is':>12}")
for T in (64, 128, 256, 512):
    s, c = secs("sequential", T), secs("chunked", T)
    print(f"{T:>5}{s:>14.3f}{c:>11.3f}{s / c:>11.1f}x", flush=True)
