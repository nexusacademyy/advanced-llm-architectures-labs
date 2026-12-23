"""time_attn.py - forward time of ONE causal attention call on this CPU, three ways:
  ours   attn.attention: the T x T matrix written out, as in section two
  math   F.scaled_dot_product_attention, MATH backend
  flash  F.scaled_dot_product_attention, FLASH_ATTENTION backend (the CPU kernel)
Batch 4, 6 heads, head size 32. 2 warm-up calls excluded, median of 7."""
import statistics, sys, time
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
import attn


def ours(q, k, v):
    return attn.attention(q, k, v)[0]


def sdpa(backend):
    def f(q, k, v):
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return f


def ms(fn, T, reps=7):
    torch.manual_seed(0)
    q, k, v = (torch.randn(4, 6, T, 32) for _ in range(3))
    with torch.no_grad():
        for _ in range(2):
            fn(q, k, v)
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn(q, k, v)
            ts.append(time.perf_counter() - t)
    return 1000 * statistics.median(ts)


if __name__ == "__main__":
    lengths = [int(a) for a in sys.argv[1:]] or [256, 512, 1024, 2048, 4096]
    print(f"torch {torch.__version__}   threads {torch.get_num_threads()}   batch 4  heads 6  head 32")
    print(f"{'T':>6} {'ours ms':>9} {'math ms':>9} {'flash ms':>9} {'ours/flash':>11}")
    for T in lengths:
        a, b, c = ms(ours, T), ms(sdpa(SDPBackend.MATH), T), ms(sdpa(SDPBackend.FLASH_ATTENTION), T)
        print(f"{T:>6,} {a:>9.1f} {b:>9.1f} {c:>9.1f} {a / c:>10.1f}x")
