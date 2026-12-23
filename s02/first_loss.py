"""One forward pass on real training text: do the shapes and the first loss make sense?"""
import math, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import data
from attn import TinyLM

ids, vocab = data.load("train")
torch.manual_seed(1337)
m = TinyLM(len(vocab))
B, T = 32, 256
ix = torch.randint(len(ids) - T - 1, (B,))
x = torch.stack([torch.from_numpy(ids[i:i + T].astype(np.int64)) for i in ix])
y = torch.stack([torch.from_numpy(ids[i + 1:i + T + 1].astype(np.int64)) for i in ix])
print("input  x", tuple(x.shape), "  target y = x shifted left by one")
print("x[0] ", repr("".join(vocab[i] for i in x[0, :40])))
print("y[0] ", repr("".join(vocab[i] for i in y[0, :40])))
logits, loss = m(x, y)
print("logits", tuple(logits.shape), "  one score per vocabulary entry, at every position")
print(f"loss at initialisation  {loss.item():.3f}")
print(f"ln(vocab) = ln({len(vocab)})     {math.log(len(vocab)):.3f}   <- a model that knows nothing")
