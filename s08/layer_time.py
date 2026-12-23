"""layer_time.py - attn.py's dense MLP against the MoE layer: forward + backward on one
training batch of tokens (32 x 256), 8 threads, 3 warm-up runs excluded, median of 15."""
import os, statistics, sys, time
sys.path.insert(0, os.getcwd())
import torch
from attn import MLP
from moe import MoE

torch.set_num_threads(8)
torch.manual_seed(0)
x = torch.randn(32, 256, 192)


def ms(layer):
    def once():
        t = time.perf_counter()
        layer(x).square().mean().backward()
        return time.perf_counter() - t
    for _ in range(3):
        once()
    return 1000 * statistics.median(once() for _ in range(15))


size = lambda m: sum(p.numel() for p in m.parameters())
dense, moe = MLP(192), MoE(192)
d, m = ms(dense), ms(moe)
print(f"torch {torch.__version__}   threads {torch.get_num_threads()}   tokens {32 * 256:,}")
print(f"multiply-adds per token   dense {2 * 192 * 768:,}   moe 2 x {2 * 192 * 384:,} + router {192 * 8:,}")
print(f"dense MLP   {size(dense):>9,} params   {d:6.1f} ms")
print(f"moe layer   {size(moe):>9,} params   {m:6.1f} ms   {m / d:.1f}x the dense time")
