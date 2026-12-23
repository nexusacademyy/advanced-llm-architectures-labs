"""Does the stack work on this CPU, and how fast is one matrix multiply?"""
import platform, statistics, time
import torch, transformers

print(f"python           {platform.python_version()}")
print(f"torch            {torch.__version__}")
print(f"transformers     {transformers.__version__}")
print(f"cuda available   {torch.cuda.is_available()}")
print(f"cpu capability   {torch.backends.cpu.get_cpu_capability()}")
print(f"torch threads    {torch.get_num_threads()}")
print()
torch.manual_seed(0)
n = 2048
a, b = torch.randn(n, n), torch.randn(n, n)
flop = 2 * n ** 3
print(f"matmul {n} x {n} fp32, 2 warm-up + 5 timed runs each")
for t in (1, torch.get_num_threads()):
    torch.set_num_threads(t)
    for _ in range(2):
        a @ b
    g = []
    for _ in range(5):
        t0 = time.perf_counter()
        a @ b
        g.append(flop / (time.perf_counter() - t0) / 1e9)
    print(f"  threads {t}:  median {statistics.median(g):6.1f} GFLOP/s   "
          f"(min {min(g):.1f}  max {max(g):.1f})")
