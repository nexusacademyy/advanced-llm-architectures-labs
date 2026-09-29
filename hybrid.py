"""hybrid.py - mostly selective SSM layers, plus ONE attention layer in the middle.
The pattern of Jamba, Zamba, Nemotron-H, Granite-4.0-H and Qwen3.5: recurrent layers
carry the sequence cheaply, a few attention layers look things up. Here: 6 ssm + 1 attn."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import ssm
from attn import CausalSelfAttention


class AttnBlock(nn.Module):
    """Pre-norm causal attention and a small MLP (hidden 256, sized to keep the budget).
    No position embedding: the SSM layers below it already carry the order."""
    def __init__(self, d, n_head=6, hidden=256):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, n_head)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class HybridLM(nn.Module):
    """layout: a string, one letter per layer - 's' a selective SSM block, 'a' attention."""
    def __init__(self, vocab, d=192, layout="sssasss", n_head=6, **kw):
        super().__init__()
        self.ctx, self.layout = 256, layout
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(AttnBlock(d, n_head) if c == "a" else ssm.Block(d, **kw)
                                    for c in layout)
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, idx, targets=None):
        x = self.tok(idx)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())
