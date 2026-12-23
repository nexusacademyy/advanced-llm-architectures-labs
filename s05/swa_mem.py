"""swa_mem.py - peak memory of ONE attention call, forward only, each in a fresh process.
Shape: batch 1, 6 heads, head size 32, T = 4096. Score elements = what the call must hold."""
import os, sys
sys.path.insert(0, os.getcwd())
import resource, subprocess, sys
import torch

T, H, HD = 4096, 6, 32


def one(kind, w):
    import attn, swa
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, H, T, HD) for _ in range(3))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with torch.no_grad():
        if kind == "full":
            attn.attention(q, k, v)
        elif kind == "masked":
            swa.sliding_attention(q, k, v, w)
        else:
            swa.banded_attention(q, k, v, w)
    return (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(f"{one(sys.argv[1], int(sys.argv[2])):.0f}")
        raise SystemExit
    print(f"one attention call   batch 1   heads {H}   head size {HD}   T {T:,}")
    print(f"{'method':<8} {'window':>6} {'score elements':>15} {'peak RSS added':>15}")
    for kind, w in (("full", T), ("masked", 64), ("banded", 1024), ("banded", 256), ("banded", 64)):
        n = H * T * (T if kind != "banded" else 2 * w)
        mib = subprocess.run([sys.executable, __file__, kind, str(w)], capture_output=True,
                             text=True, check=True).stdout.strip()
        print(f"{kind:<8} {w:>6} {n:>15,} {mib:>11} MiB")
