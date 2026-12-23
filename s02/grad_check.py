"""One backward pass through TinyLM: does every parameter receive a gradient?"""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import data
from attn import TinyLM

ids, vocab = data.load("train")
torch.manual_seed(1337)
m = TinyLM(len(vocab))
x = torch.from_numpy(ids[:257].astype(np.int64))[None]
_, loss = m(x[:, :-1], x[:, 1:])
loss.backward()
ps = list(m.named_parameters())
none = [n for n, p in ps if p.grad is None]
zero = [n for n, p in ps if p.grad is not None and p.grad.abs().max() == 0]
print(f"parameter tensors   {len(ps)}")
print(f"with no gradient    {len(none)}")
print(f"with all-zero grad  {len(zero)}")
for n in ("tok.weight", "pos.weight", "blocks.0.attn.qkv.weight", "blocks.3.mlp.down.weight",
          "head.weight"):
    print(f"  {n:<28} grad norm {dict(ps)[n].grad.norm().item():.4f}")
