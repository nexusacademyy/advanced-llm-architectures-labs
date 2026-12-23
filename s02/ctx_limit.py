"""The position table has 256 rows. What happens at position 257?"""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import data
from attn import TinyLM

_, vocab = data.load("train")
torch.manual_seed(1337)
m = TinyLM(len(vocab)).eval()
print(f"position embedding table: {tuple(m.pos.weight.shape)}")
for T in (256, 257):
    try:
        with torch.no_grad():
            logits, _ = m(torch.zeros(1, T, dtype=torch.long))
        print(f"T = {T}: logits {tuple(logits.shape)}")
    except IndexError as e:
        print(f"T = {T}: IndexError - {str(e).splitlines()[0][:60]}")
print("so the sampler feeds only the last m.ctx characters: idx[:, -m.ctx:]")
