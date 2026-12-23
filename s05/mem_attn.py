"""mem_attn.py - peak memory of ONE causal attention call, forward only, each in a fresh
process: MATH builds the T x T scores, FLASH walks them in blocks. Batch 1, 6 heads, head 32."""
import resource, subprocess, sys
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


def one(name, T):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 6, T, 32) for _ in range(3))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with torch.no_grad(), sdpa_kernel(getattr(SDPBackend, name)):
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(f"{one(sys.argv[1], int(sys.argv[2])):.0f}")
        raise SystemExit
    print(f"{'T':>6} {'T x T x 6 heads, float32':>25} {'MATH peak added':>16} {'FLASH peak added':>17}")
    for T in (2048, 4096, 8192):
        run = lambda n: subprocess.run([sys.executable, __file__, n, str(T)], capture_output=True,
                                       text=True, check=True).stdout.strip()
        print(f"{T:>6,} {6 * T * T * 4 / 2**20:>21,.0f} MiB {int(run('MATH')):>12,} MiB {int(run('FLASH_ATTENTION')):>13,} MiB")
