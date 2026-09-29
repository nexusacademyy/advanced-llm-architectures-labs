"""ssm.py - a selective state space layer in plain PyTorch: no mamba-ssm, no CUDA kernels.
Mamba (Gu & Dao 2023, arXiv 2312.00752) made the step size, B and C functions of the input.
We give each head ONE decay rate A, the restriction Mamba-2 made (arXiv 2405.21060).
Per head, for every channel p and state n:
    h_t = exp(delta_t * A) * h_(t-1)  +  delta_t * x_t * B_t        y_t = h_t . C_t + D * x_t"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def discretise(x, delta, A):
    """Zero-order hold for the decay, a plain Euler step for the input (as Mamba's code does).
    x: (b, t, h, p)   delta: (b, t, h)   A: (h,)  ->  log decay (b, t, h), input (b, t, h, p)"""
    log_decay = delta * A                                       # <= 0, because A < 0
    return log_decay, x * delta[..., None]


def scan_sequential(log_decay, u, Bm, Cm):
    """The recurrence exactly as written, one time step after another."""
    b, t, h, p = u.shape
    state = u.new_zeros(b, h, p, Bm.size(-1))                   # (b, h, p, n): fixed size
    ys = []
    for i in range(t):
        a = torch.exp(log_decay[:, i])[..., None, None]         # in (0, 1]: forget a little
        state = a * state + u[:, i, :, :, None] * Bm[:, i, None, None, :]
        ys.append((state * Cm[:, i, None, None, :]).sum(-1))    # read out through C
    return torch.stack(ys, dim=1)


def scan_chunked_naive(log_decay, u, Bm, Cm, chunk=32):
    """Same algebra, all steps of a chunk at once: h_t = P_t * cumsum(inputs / P_s).
    P is the running product of decays, so 1 / P explodes once the decays compound."""
    b, t, h, p = u.shape
    state = u.new_zeros(b, h, p, Bm.size(-1))
    ys = []
    for s in range(0, t, chunk):
        P = torch.exp(torch.cumsum(log_decay[:, s:s + chunk], dim=1))[..., None, None]
        inp = u[:, s:s + chunk, :, :, None] * Bm[:, s:s + chunk, None, None, :]
        hs = P * (state[:, None] + torch.cumsum(inp / P, dim=1))
        ys.append((hs * Cm[:, s:s + chunk, None, None, :]).sum(-1))
        state = hs[:, -1]
    return torch.cat(ys, dim=1)


def segsum(a):
    """(..., l) -> (..., l, l): entry [i, j] = a[j+1] + ... + a[i] for j <= i, else -inf.
    Differences of log decays are <= 0, so exp() of them never overflows."""
    cs = torch.cumsum(a, dim=-1)
    out = cs[..., :, None] - cs[..., None, :]
    keep = torch.ones(a.size(-1), a.size(-1), dtype=torch.bool).tril()
    return out.masked_fill(~keep, float("-inf"))


def scan_chunked(log_decay, u, Bm, Cm, chunk=32):
    """Stable chunked scan (the minimal SSD form of the Mamba-2 paper): matrix products
    inside each chunk, a short recurrence between chunks, all decays in log space."""
    b, t, h, p = u.shape
    if t % chunk:                               # pad the end to whole chunks, then crop
        pad = lambda v: F.pad(v, (0, 0) * (v.dim() - 2) + (0, -t % chunk))
        return scan_chunked(*map(pad, (log_decay, u, Bm, Cm)), chunk=chunk)[:, :t]
    c, n = t // chunk, Bm.size(-1)
    a = log_decay.view(b, c, chunk, h).permute(0, 3, 1, 2)      # (b, h, c, l)
    x = u.view(b, c, chunk, h, p).permute(0, 3, 1, 2, 4)        # (b, h, c, l, p)
    Bc, Cc = Bm.view(b, 1, c, chunk, n), Cm.view(b, 1, c, chunk, n)
    acs = torch.cumsum(a, dim=-1)
    # 1. inside each chunk: like causal attention, C.B scores times a decay matrix
    y = ((Cc @ Bc.transpose(-1, -2)) * torch.exp(segsum(a))) @ x
    # 2. the state each chunk leaves behind, from its own inputs only
    states = (x * torch.exp(acs[..., -1:] - acs)[..., None]).transpose(-1, -2) @ Bc
    # 3. carry the states from chunk to chunk (c steps, not t)
    states = torch.cat([torch.zeros_like(states[:, :, :1]), states], dim=2)
    carry = torch.exp(segsum(F.pad(acs[..., -1], (1, 0))))      # (b, h, c+1, c+1)
    states = torch.einsum("bhzc,bhcpn->bhzpn", carry, states)[:, :, :-1]
    # 4. what the carried-in state contributes to every position of the chunk
    y = y + (Cc @ states.transpose(-1, -2)) * torch.exp(acs)[..., None]
    return y.permute(0, 2, 3, 1, 4).reshape(b, t, h, p)


class SelectiveSSM(nn.Module):
    """Expand, causal depthwise conv, selective scan, gate, project back."""
    def __init__(self, d, n=48, head_dim=32, expand=2, conv=4, scan="chunked"):
        super().__init__()
        di = expand * d
        self.h, self.p, self.n, self.scan = di // head_dim, head_dim, n, scan
        self.in_proj = nn.Linear(d, 2 * di, bias=False)         # x branch and gate branch z
        self.conv = nn.Conv1d(di, di, conv, groups=di, padding=conv - 1)
        self.x_proj = nn.Linear(di, 2 * n + self.h, bias=False)  # B, C and delta FROM x
        self.dt_bias = nn.Parameter(torch.full((self.h,), -2.0))
        self.A_log = nn.Parameter(torch.log(torch.linspace(1, 16, self.h)))
        self.D = nn.Parameter(torch.ones(self.h))
        self.out_proj = nn.Linear(di, d, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        xs, z = self.in_proj(x).chunk(2, dim=-1)
        xs = F.silu(self.conv(xs.transpose(1, 2))[..., :t].transpose(1, 2))  # crop = causal
        Bm, Cm, dt = self.x_proj(xs).split([self.n, self.n, self.h], dim=-1)
        delta = F.softplus(dt + self.dt_bias)                   # one step size per token
        A = -torch.exp(self.A_log)                              # always negative: stable
        xh = xs.view(b, t, self.h, self.p)
        log_decay, u = discretise(xh, delta, A)
        scan = scan_sequential if self.scan == "sequential" else scan_chunked
        y = scan(log_decay, u, Bm, Cm) + xh * self.D[:, None]
        return self.out_proj(y.reshape(b, t, -1) * F.silu(z))   # the gate


class Block(nn.Module):
    def __init__(self, d, **kw):
        super().__init__()
        self.ln, self.ssm = nn.LayerNorm(d), SelectiveSSM(d, **kw)

    def forward(self, x):
        return x + self.ssm(self.ln(x))


class MambaLM(nn.Module):
    """No attention, no MLP, no position embedding: the recurrence carries the order."""
    def __init__(self, vocab, d=192, n_layer=7, **kw):
        super().__init__()
        self.ctx = 256                          # sample.py's window; the state has no limit
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, **kw) for _ in range(n_layer))
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, idx, targets=None):
        x = self.tok(idx)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())
