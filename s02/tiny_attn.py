"""Four tokens, one head, two dimensions: every number of attention() on one screen."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
from attn import attention

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)
q, k, v = (torch.randn(1, 1, 4, 2) for _ in range(3))
y, w = attention(q, k, v)
T, hd = 4, 2
scores = q @ k.transpose(-2, -1) / hd ** 0.5
future = torch.ones(T, T, dtype=torch.bool).triu(diagonal=1)
print("scores = q @ k.T / sqrt(2)          (row = query position, column = key position)")
print(scores[0, 0])
print("after the causal mask")
print(scores.masked_fill(future, float("-inf"))[0, 0])
print("softmax weights w")
print(w[0, 0])
print("row sums", w[0, 0].sum(-1))
print("output w @ v, one row per position:", tuple(y.shape))
