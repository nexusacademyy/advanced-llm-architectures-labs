"""linear_attn.py - linear attention (Katharopoulos et al. 2020, "Transformers are RNNs").
softmax(q k) is replaced by phi(q) . phi(k), phi(x) = elu(x) + 1, so the sum over the past
can be carried in a fixed-size state. Two forms of the SAME layer:
  parallel    (phi(Q) phi(K)^T, causally masked) V, normalised    - for training
  recurrent   S += phi(k) v^T,  z += phi(k),  y = phi(q) S / phi(q) z  - one token at a time"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import attn


def phi(x):
    return F.elu(x) + 1                                         # positive, so weights stay >= 0


def linear_parallel(q, k, v, eps=1e-6):
    q, k = phi(q), phi(k)
    a = (q @ k.transpose(-2, -1)).tril()                        # causal, but NO softmax
    return (a @ v) / (a.sum(-1, keepdim=True) + eps)


def linear_recurrent(q, k, v, eps=1e-6):
    q, k = phi(q), phi(k)
    B, H, T, hd = q.shape
    S = q.new_zeros(B, H, hd, v.size(-1))                       # the whole past, hd x hd
    z = q.new_zeros(B, H, hd)
    out = []
    for t in range(T):
        S = S + k[:, :, t, :, None] * v[:, :, t, None, :]
        z = z + k[:, :, t]
        num = (q[:, :, t, None, :] @ S).squeeze(-2)
        out.append(num / ((q[:, :, t] * z).sum(-1, keepdim=True) + eps))
    return torch.stack(out, dim=2), S, z


class LinearSelfAttention(attn.CausalSelfAttention):
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        y = linear_parallel(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class LinearLM(attn.TinyLM):
    def __init__(self, vocab, d=192, n_layer=4, n_head=6, ctx=256):
        super().__init__(vocab, d, n_layer, n_head, ctx)
        for blk in self.blocks:
            blk.attn = LinearSelfAttention(d, n_head)
