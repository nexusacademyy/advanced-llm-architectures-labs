"""How much context each scored character gets changes the number: stride 256 vs 128."""
import os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import metrics
from attn import TinyLM

ck = torch.load("checkpoints/attn.pt")
m = TinyLM(len(ck["vocab"]))
m.load_state_dict(ck["model"])
for stride in (256, 128):
    t = time.perf_counter()
    q = metrics.report(metrics.val_nats(m, stride=stride))
    ctx = "0 to 255" if stride == 256 else "at least 128"
    print(f"stride {stride}: context {ctx:<13} {q['bpc']:.4f} bits/char   {time.perf_counter() - t:5.1f} s")
