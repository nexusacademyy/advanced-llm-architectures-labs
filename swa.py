"""swa.py - sliding-window attention: position i sees only positions i-window+1 .. i.
Two ways to compute the SAME thing:
  masked   the full T x T score matrix, with the far past masked out (what training uses)
  banded   query blocks of `window`, each scored against two key blocks: T x 2*window
Same parameters as attn.TinyLM; only the attention pattern changes."""
import math
from functools import partial
import torch
import torch.nn.functional as F
import attn


def band_mask(T, window):
    """True = masked: the future, and everything `window` or more positions back."""
    i = torch.arange(T)
    back = i[:, None] - i[None, :]
    return (back < 0) | (back >= window)


def sliding_attention(q, k, v, window):
    T, hd = q.size(-2), q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(hd)            # still (B, H, T, T)
    scores = scores.masked_fill(band_mask(T, window), float("-inf"))
    return F.softmax(scores, dim=-1) @ v


def banded_attention(q, k, v, window):
    """The same result without the T x T matrix. T must be a multiple of window."""
    B, H, T, hd = q.shape
    n, w = T // window, window
    qb = q.view(B, H, n, w, hd)
    kb, vb = k.view(B, H, n, w, hd), v.view(B, H, n, w, hd)
    pad = lambda t: torch.cat([torch.zeros_like(t[:, :, :1]), t[:, :, :-1]], dim=2)
    k2 = torch.cat([pad(kb), kb], dim=3)                        # previous block + own block
    v2 = torch.cat([pad(vb), vb], dim=3)
    scores = qb @ k2.transpose(-2, -1) / math.sqrt(hd)          # (B, H, n, w, 2w)
    qpos = torch.arange(w)[:, None] + w                         # query's place in the 2w keys
    back = qpos - torch.arange(2 * w)[None, :]
    far = (back < 0) | (back >= w)
    first = torch.zeros(n, 1, 2 * w, dtype=torch.bool)
    first[0, :, :w] = True                                      # block 0 has no previous block
    scores = scores.masked_fill(far | first, float("-inf"))
    return (F.softmax(scores, dim=-1) @ v2).reshape(B, H, T, hd)


class SlidingSelfAttention(attn.CausalSelfAttention):
    def __init__(self, d, n_head, window):
        super().__init__(d, n_head)
        self.window = window

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        y = sliding_attention(q, k, v, self.window)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class SlidingLM(attn.TinyLM):
    def __init__(self, vocab, window=64, d=192, n_layer=4, n_head=6, ctx=256):
        super().__init__(vocab, d, n_layer, n_head, ctx)
        for blk in self.blocks:                                 # swap the attention only
            blk.attn = SlidingSelfAttention(d, n_head, window)


SWA16 = partial(SlidingLM, window=16)
SWA64 = partial(SlidingLM, window=64)
