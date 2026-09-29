"""moe.py - a mixture-of-experts feed-forward layer: a router, the top 2 of 8 experts, a
weighted combine. Same compute per token as attn.py's MLP: two experts of hidden 384 do the
work of one MLP of 768. Balance: the Switch Transformer loss N * sum(f_i * P_i), weight 0.01."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from attn import CausalSelfAttention


class Expert(nn.Module):
    """One expert is an ordinary MLP, half as wide as the dense one."""
    def __init__(self, d, hidden):
        super().__init__()
        self.up, self.down = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class MoE(nn.Module):
    def __init__(self, d, n_expert=8, top_k=2, hidden=384):
        super().__init__()
        self.n, self.k = n_expert, top_k
        self.router = nn.Linear(d, n_expert)              # one score per expert, per token
        self.experts = nn.ModuleList(Expert(d, hidden) for _ in range(n_expert))
        self.picks = torch.zeros(n_expert)                # counted between log lines

    def forward(self, x):
        B, T, D = x.shape
        x = x.reshape(-1, D)                               # every token is routed on its own
        probs = F.softmax(self.router(x), dim=-1)          # (tokens, experts)
        w, idx = probs.topk(self.k, dim=-1)                # the k best experts per token
        w = w / w.sum(-1, keepdim=True)                    # their weights now sum to 1
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)  # the tokens that picked expert e
            if len(tok):
                out.index_add_(0, tok, w[tok, slot, None] * expert(x[tok]))
        f = torch.bincount(idx.flatten(), minlength=self.n).float() / idx.numel()
        self.picks += f.detach() * len(x)
        self.aux = self.n * (f * probs.mean(0)).sum()      # 1.0 when perfectly even
        return out.view(B, T, D)


class MoEBlock(nn.Module):
    """attn.py's Block with its MLP swapped for the MoE layer."""
    def __init__(self, d, n_head, **kw):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, n_head)
        self.ln2, self.moe = nn.LayerNorm(d), MoE(d, **kw)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.moe(self.ln2(x))


class MoELM(nn.Module):
    """TinyLM with MoE blocks. aux = weight of the balance loss; tilt = a head start added to
    the router bias of experts 0 and 1 at init (zero unless a lab collapses it on purpose)."""
    aux, tilt = 0.01, 0.0

    def __init__(self, vocab, d=192, n_layer=4, n_head=6, ctx=256, **kw):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(MoEBlock(d, n_head, **kw) for _ in range(n_layer))
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)
        for b in self.blocks:
            b.moe.router.bias.data[:2] += self.tilt

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if self.training and self.aux:                     # val loss stays pure cross entropy
            loss = loss + self.aux * sum(b.moe.aux for b in self.blocks) / len(self.blocks)
        return logits, loss

    def load_line(self):
        """Per layer: the busiest expert's share of picks as a multiple of an even share, and
        how many experts got under 1 % of picks. Resets the counters."""
        out = []
        for b in self.blocks:
            s = b.moe.picks / b.moe.picks.sum()
            out.append(f"{s.max().item() * b.moe.n:.2f}x/{int((s < 0.01).sum())}")
            b.moe.picks.zero_()
        return "       busiest/idle per layer  " + "  ".join(out)

    def note(self):
        """For results.md: the parameters one token actually passes through."""
        e, size = self.blocks[0].moe, lambda m: sum(p.numel() for p in m.parameters())
        idle = len(self.blocks) * (e.n - e.k) * size(e.experts[0])   # experts a token skips
        return f", {(size(self) - idle) / 1e6:.2f}M active"


class MoENoAux(MoELM):
    aux = 0.0


class MoETilt(MoELM):
    aux, tilt = 0.0, 3.0


class MoETiltAux(MoELM):
    aux, tilt = 0.01, 3.0
