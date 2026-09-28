"""attn.py - the baseline: causal self-attention with the T x T matrix written out in full."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def attention(q, k, v, causal=True):
    """q, k, v: (batch, heads, T, head_dim). Returns the output and the T x T weights."""
    T, hd = q.size(-2), q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(hd)            # (B, H, T, T)
    if causal:
        future = torch.ones(T, T, dtype=torch.bool).triu(diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))      # no peeking ahead
    w = F.softmax(scores, dim=-1)                               # each row sums to 1
    return w @ v, w


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, causal=True):
        super().__init__()
        assert d % n_head == 0
        self.h, self.causal = n_head, causal
        self.qkv = nn.Linear(d, 3 * d)          # queries, keys and values in one matmul
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        y, _ = attention(q, k, v, self.causal)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    """Pre-norm: normalise, transform, ADD back. The residual path is never normalised."""
    def __init__(self, d, n_head, causal=True):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, n_head, causal)
        self.ln2, self.mlp = nn.LayerNorm(d), MLP(d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    """Decoder-only: token + position embeddings, n_layer blocks, final norm, logits."""
    def __init__(self, vocab, d=192, n_layer=4, n_head=6, ctx=256, causal=True):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, n_head, causal) for _ in range(n_layer))
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())
