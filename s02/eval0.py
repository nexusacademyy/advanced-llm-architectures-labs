"""Quality of the UNTRAINED baseline, and of a model that guesses uniformly, on the fixed slice."""
import math, os, sys
sys.path.insert(0, os.getcwd())
import torch
import data, metrics
from attn import TinyLM

_, vocab = data.load("val")
torch.manual_seed(1337)
q = metrics.report(metrics.val_nats(TinyLM(len(vocab))))
u = metrics.report(math.log(len(vocab)))
print(f"eval slice: first {metrics.EVAL_CHARS:,} val characters, windows of {metrics.CTX}")
print(f"{'':<22}{'loss (nats)':>12}{'perplexity':>12}{'bits/char':>11}")
print(f"{'uniform over 76':<22}{u['loss']:>12.3f}{u['ppl']:>12.2f}{u['bpc']:>11.3f}")
print(f"{'untrained TinyLM':<22}{q['loss']:>12.3f}{q['ppl']:>12.2f}{q['bpc']:>11.3f}")
