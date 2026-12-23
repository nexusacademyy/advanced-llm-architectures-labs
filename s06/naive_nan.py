"""naive_nan.py - the naive chunked scan against the sequential one, on the inputs a freshly
initialised layer really produces for a batch of 4 x 256. Chunk size is the only change."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F
import ssm


def pieces(m, x):
    """Everything forward() computes up to the scan: log decay, input, B, C."""
    b, t, _ = x.shape
    xs, _ = m.in_proj(x).chunk(2, dim=-1)
    xs = F.silu(m.conv(xs.transpose(1, 2))[..., :t].transpose(1, 2))
    Bm, Cm, dt = m.x_proj(xs).split([m.n, m.n, m.h], dim=-1)
    delta = F.softplus(dt + m.dt_bias)
    return (*ssm.discretise(xs.view(b, t, m.h, m.p), delta, -torch.exp(m.A_log)), Bm, Cm)


if __name__ == "__main__":
    torch.manual_seed(0)
    m = ssm.SelectiveSSM(192)
    with torch.no_grad():
        ld, u, Bm, Cm = pieces(m, torch.randn(4, 256, 192))
        ref = ssm.scan_sequential(ld, u, Bm, Cm)
        worst = (-ld).amax().item()
        print(f"largest single-step log decay: -{worst:.2f}   float32 exp() overflows past 88.7")
        print(f"{'chunk':>6}{'worst log P':>13}{'max error':>12}{'NaN outputs':>13}")
        for c in (8, 16, 32, 64, 128, 256):
            y = ssm.scan_chunked_naive(ld, u, Bm, Cm, chunk=c)
            lp = ld.view(4, -1, c, m.h).cumsum(2).amin().item()
            err = (y - ref).abs().nan_to_num(nan=float("inf")).max().item()
            print(f"{c:>6}{lp:>13.1f}{err:>12.2e}{torch.isnan(y).sum().item():>13,}")
