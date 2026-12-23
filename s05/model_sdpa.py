"""model_sdpa.py - the baseline TinyLM with its attention swapped for SDPA (default backend):
same weights, same batch. Does the loss match, and what does one training step cost?"""
import os, sys
sys.path.insert(0, os.getcwd())
import statistics, time
import torch
import torch.nn.functional as F
import attn, data
from train import get_batch

ours = attn.attention


def sdpa(q, k, v, causal=True):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal), None


ids, vocab = data.load("train")
torch.manual_seed(1337)
m = attn.TinyLM(len(vocab))
opt = torch.optim.SGD(m.parameters(), lr=0.0)            # lr 0: steps cost the same, weights stay
x, y = get_batch(ids, torch.Generator().manual_seed(1337))
print(f"TinyLM {sum(p.numel() for p in m.parameters()):,} params   batch 32 x 256   "
      f"threads {torch.get_num_threads()}")
for name, fn in (("ours", ours), ("sdpa", sdpa)):
    attn.attention = fn
    loss = m(x, y)[1]
    ts = []
    for _ in range(12):
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        m(x, y)[1].backward()
        opt.step()
        ts.append(time.perf_counter() - t)
    print(f"{name}   loss {loss.item():.6f}   forward + backward "
          f"{statistics.median(ts[2:]):.3f} s/step (median of 10, 2 warm-up excluded)")
