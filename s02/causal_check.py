"""Change one future token. If the mask works, no earlier position can notice."""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import data
from attn import TinyLM

ids, vocab = data.load("val")
x = torch.from_numpy(ids[:256].astype(np.int64))[None]
x2 = x.clone()
x2[0, 100] = (x2[0, 100] + 1) % len(vocab)          # edit position 100 only
for causal in (True, False):
    torch.manual_seed(1337)
    m = TinyLM(len(vocab), causal=causal).eval()
    with torch.no_grad():
        d = (m(x)[0] - m(x2)[0]).abs().amax(-1)[0]   # biggest change at each position
    print(f"causal={causal!s:<5}  positions 0-99 max change {d[:100].max().item():.2e}"
          f"   positions 100-255 max change {d[100:].max().item():.2e}")
