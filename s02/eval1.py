"""Quality of the TRAINED baseline: val and train slices, same metric, same code."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import metrics
from attn import TinyLM

ck = torch.load("checkpoints/attn.pt")
m = TinyLM(len(ck["vocab"]))
m.load_state_dict(ck["model"])
print(f"checkpoint: {ck['steps']} steps, seed {ck['seed']}, corpus {ck['corpus_sha256'][:12]}")
print(f"{'':<22}{'loss (nats)':>12}{'perplexity':>12}{'bits/char':>11}")
for split in ("val", "train"):
    q = metrics.report(metrics.val_nats(m, split=split))
    print(f"{split + ' slice':<22}{q['loss']:>12.4f}{q['ppl']:>12.3f}{q['bpc']:>11.4f}")
