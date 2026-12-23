"""Where bench.py's peak RSS comes from: the process's peak so far, after each stage."""
import os, resource, sys
sys.path.insert(0, os.getcwd())


def peak(stage):
    print(f"{stage:<40}{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:>7,.0f} MiB")


import torch
peak("import torch")
import data, metrics
from attn import TinyLM
from train import get_batch
ids, vocab = data.load("train")
peak("+ train ids loaded (uint8)")
torch.manual_seed(1337)
m = TinyLM(len(vocab))
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
peak("+ model and optimiser built")
_, loss = m(*get_batch(ids, torch.Generator().manual_seed(1337)))
loss.backward()
opt.step()
peak("+ one training step, batch 32 x 256")
metrics.val_nats(m, n_chars=64 * 256)
peak("+ one evaluation batch, 64 x 256")
