"""The L13 sampler again - same seed, same prompt, 200 characters - from the TRAINED weights."""
import os, sys, textwrap
sys.path.insert(0, os.getcwd())
import torch
from attn import TinyLM

ck = torch.load("checkpoints/attn.pt")
vocab = ck["vocab"]
torch.manual_seed(1337)
m = TinyLM(len(vocab)).eval()
m.load_state_dict(ck["model"])
print(f"checkpoint: {ck['steps']} steps, seed {ck['seed']}")
idx = torch.tensor([[vocab.index(c) for c in "Once upon a time"]])
with torch.no_grad():
    for _ in range(200):
        logits, _ = m(idx[:, -m.ctx:])
        nxt = torch.multinomial(logits[0, -1].softmax(-1), 1)
        idx = torch.cat([idx, nxt[None]], dim=1)
text = "".join(vocab[i] for i in idx[0])
print(textwrap.fill(text.replace("\n", " | "), 96))
