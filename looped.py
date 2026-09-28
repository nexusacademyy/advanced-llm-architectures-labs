"""looped.py - looped depth: ONE pre-norm block, run n_loop times, weights tied across depth.
Same interface as attn.TinyLM. The parameters the baseline spends on four blocks are spent
here on WIDTH (d=376), so the two rows are compared at equal parameters."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from attn import Block


class LoopedLM(nn.Module):
    def __init__(self, vocab, d=376, n_loop=4, n_head=8, ctx=256):
        super().__init__()
        self.ctx, self.n_loop = ctx, n_loop
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.block = Block(d, n_head)                  # one block, not a ModuleList
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, idx, targets=None, n_loop=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        for _ in range(n_loop or self.n_loop):         # the same weights, again and again
            x = self.block(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())
