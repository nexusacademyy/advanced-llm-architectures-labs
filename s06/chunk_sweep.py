"""chunk_sweep.py - the chunk size is a trade: big chunks do more work inside (l x l
matrices), small chunks carry more states between chunks. ONE layer, batch 32, T 256."""
import os, sys, statistics, time
sys.path.insert(0, os.getcwd())
import torch
import ssm

torch.set_num_threads(8)
torch.manual_seed(0)
m = ssm.SelectiveSSM(192)
x = torch.randn(32, 256, 192)
orig = ssm.scan_chunked
print(f"{'chunk':>6}{'chunks':>8}{'fwd+bwd s':>11}")
for c in (8, 16, 32, 64, 128, 256):
    ssm.scan_chunked = lambda *a, c=c: orig(*a, chunk=c)

    def one():
        t = time.perf_counter()
        m(x).sum().backward()
        return time.perf_counter() - t
    one()
    print(f"{c:>6}{256 // c:>8}{statistics.median(one() for _ in range(3)):>11.3f}", flush=True)
