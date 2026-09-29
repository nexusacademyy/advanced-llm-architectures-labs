"""memory.py - a content-addressed memory, read and written by attention.
Task: associative recall. The input is 8 (key, value) pairs, then one of the keys;
the answer is its value. 16 possible keys, 16 possible values, no position used.
SlotMemory: N fixed slots. PairMemory: one slot per pair (what a KV cache is)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

KEYS, VALUES, PAIRS = 16, 16, 8


def batch(n, g):
    """n sequences of 8 distinct keys with random values, and one key asked about."""
    k = torch.stack([torch.randperm(KEYS, generator=g)[:PAIRS] for _ in range(n)])
    v = torch.randint(0, VALUES, (n, PAIRS), generator=g)
    i = torch.randint(0, PAIRS, (n,), generator=g)
    q = k[torch.arange(n), i]
    return k, v, q, v[torch.arange(n), i]


class SlotMemory(nn.Module):
    def __init__(self, n_slots, d=32):
        super().__init__()
        self.key = nn.Embedding(KEYS, d)                 # what a key looks like
        self.val = nn.Embedding(VALUES, d)               # what a value looks like
        self.addr = nn.Parameter(torch.randn(n_slots, d))  # one address per slot
        self.out = nn.Linear(d, VALUES)

    def address(self, k):
        """content-based addressing: compare the key with every slot's address"""
        return F.softmax(self.key(k) @ self.addr.T, dim=-1)       # (..., n_slots)

    def forward(self, k, v, q):
        w = self.address(k)                              # write weights (B, 8, N)
        mem = w.transpose(1, 2) @ self.val(v)            # write: add each value into its slots
        r = self.address(q).unsqueeze(1) @ mem           # read: same addressing, the asked key
        return self.out(r.squeeze(1))


class PairMemory(nn.Module):
    """one slot per pair: keys stay keys, values stay values, read by attention"""
    def __init__(self, d=32):
        super().__init__()
        self.key, self.val = nn.Embedding(KEYS, d), nn.Embedding(VALUES, d)
        self.out = nn.Linear(d, VALUES)

    def forward(self, k, v, q):
        a = F.softmax(self.key(q).unsqueeze(1) @ self.key(k).transpose(1, 2), dim=-1)
        return self.out((a @ self.val(v)).squeeze(1))
