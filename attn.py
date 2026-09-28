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
