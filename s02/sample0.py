"""What does the untrained baseline write? Sample 200 characters, one at a time."""
import os, sys, textwrap
sys.path.insert(0, os.getcwd())
import torch
import data
from attn import TinyLM

_, vocab = data.load("train")
torch.manual_seed(1337)
m = TinyLM(len(vocab)).eval()
idx = torch.tensor([[vocab.index(c) for c in "Once upon a time"]])
with torch.no_grad():
    for _ in range(200):
        logits, _ = m(idx[:, -m.ctx:])
        nxt = torch.multinomial(logits[0, -1].softmax(-1), 1)
        idx = torch.cat([idx, nxt[None]], dim=1)
text = "".join(vocab[i] for i in idx[0])
print(textwrap.fill(text.replace("\n", " | "), 96))
