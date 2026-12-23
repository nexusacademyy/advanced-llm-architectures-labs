"""recursive.py - meaning one of "recursive": ONE composition function applied over a tree,
children to parent (Pollack 1990; Socher et al. 2013; Tai et al. 2015).
Leaves are digit embeddings, inner nodes combine their two children with the same weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RvNN(nn.Module):
    """Plain recursive network: parent = tanh(W [left ; right] + op_bias)."""
    def __init__(self, d=64, n_out=10):
        super().__init__()
        self.leaf = nn.Embedding(10, d)             # digits 0-9
        self.op = nn.Embedding(2, d)                # + and -, one bias vector each
        self.W = nn.Linear(2 * d, d)                # THE composition, shared by every node
        self.out = nn.Linear(d, n_out)

    def compose(self, hl, hr, op):
        return torch.tanh(self.W(torch.cat([hl, hr], -1)) + self.op(op))

    def encode(self, t):
        """Step by step: recurse to the leaves, compose on the way back up."""
        if isinstance(t, int):
            return self.leaf(torch.tensor(t))
        return self.compose(self.encode(t[1]), self.encode(t[2]), torch.tensor("+-".index(t[0])))

    def forward_batch(self, f):
        """The same maths for a whole forest, one tree level at a time (see flatten)."""
        h = self.leaf(f["tok"]) * f["is_leaf"].unsqueeze(1)
        for lvl in range(1, f["max_h"] + 1):
            idx = f["levels"][lvl]
            new = self.compose(h[f["left"][idx]], h[f["right"][idx]], f["tok"][idx])
            h = h.index_copy(0, idx, new)           # out of place, so autograd keeps every level
        return self.out(h[f["root"]])


def flatten(trees):
    """A forest as flat arrays: token, children, height. Parents always after their children."""
    tok, left, right, height, leaf, roots = [], [], [], [], [], []

    def walk(t):
        if isinstance(t, int):
            tok.append(t); left.append(0); right.append(0); height.append(0); leaf.append(1.0)
            return len(tok) - 1
        l, r = walk(t[1]), walk(t[2])
        tok.append("+-".index(t[0])); left.append(l); right.append(r)
        height.append(1 + max(height[l], height[r])); leaf.append(0.0)
        return len(tok) - 1
    for t in trees:
        roots.append(walk(t))
    height = torch.tensor(height)
    mh = int(height.max())
    return {"tok": torch.tensor(tok), "left": torch.tensor(left), "right": torch.tensor(right),
            "is_leaf": torch.tensor(leaf), "root": torch.tensor(roots), "max_h": mh,
            "levels": [torch.nonzero(height == k).flatten() for k in range(mh + 1)]}


class TreeLSTM(nn.Module):
    """Binary Tree-LSTM (Tai et al. 2015): an input gate, an output gate and ONE FORGET GATE
    PER CHILD, so a parent can keep one child's memory cell and drop the other's."""
    def __init__(self, d=64, n_out=10):
        super().__init__()
        self.d = d
        self.leaf = nn.Embedding(10, d)
        self.op = nn.Embedding(2, d)
        self.Wx = nn.Linear(d, 5 * d)               # i, f_left, f_right, o, u from the node's input
        self.U = nn.Linear(2 * d, 5 * d, bias=False)  # ... and from both children's h
        self.out = nn.Linear(d, n_out)

    def cell(self, x, hl, hr, cl, cr):
        i, fl, fr, o, u = (self.Wx(x) + self.U(torch.cat([hl, hr], -1))).chunk(5, -1)
        c = torch.sigmoid(i) * torch.tanh(u) + torch.sigmoid(fl) * cl + torch.sigmoid(fr) * cr
        return torch.sigmoid(o) * torch.tanh(c), c

    def forward_batch(self, f):
        n, d = len(f["tok"]), self.d
        z = torch.zeros(n, d)
        lv = f["levels"][0]                          # leaves: no children, zero h and c
        hl = torch.zeros(len(lv), d)
        h0, c0 = self.cell(self.leaf(f["tok"][lv]), hl, hl, hl, hl)
        h, c = z.index_copy(0, lv, h0), z.index_copy(0, lv, c0)
        for lvl in range(1, f["max_h"] + 1):
            idx = f["levels"][lvl]
            L, R = f["left"][idx], f["right"][idx]
            hn, cn = self.cell(self.op(f["tok"][idx]), h[L], h[R], c[L], c[R])
            h, c = h.index_copy(0, idx, hn), c.index_copy(0, idx, cn)
        return self.out(h[f["root"]])
