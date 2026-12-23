"""One set of predictions, two perplexities: per character, and per word of the same text."""
import math, os, sys
sys.path.insert(0, os.getcwd())
import torch
import data, metrics
from attn import TinyLM

ck = torch.load("checkpoints/attn.pt")
m = TinyLM(len(ck["vocab"]))
m.load_state_dict(ck["model"])
ids, vocab = data.load("val")
text = "".join(vocab[i] for i in ids[1:metrics.EVAL_CHARS + 1])   # the characters scored
nats = metrics.val_nats(m)
total = nats * len(text)
words = len(text.split())
print(f"scored characters  {len(text):>9,}")
print(f"words in them      {words:>9,}   ({len(text) / words:.2f} characters per word)")
print(f"total loss         {total:>12,.0f} nats")
print(f"per character      perplexity {math.exp(total / len(text)):>9.3f}   "
      f"bits {total / len(text) / metrics.LN2:6.3f}")
print(f"per word           perplexity {math.exp(total / words):>9.1f}   "
      f"bits {total / words / metrics.LN2:6.3f}")
