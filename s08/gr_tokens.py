"""gr_tokens.py - the short prompt, token by token: which 8 of the 32 experts one layer chose, and the
weight of the strongest. Reads the choices recorded by gr_trace.py; loads no model."""
import sys
from gr_common import ROUTES, tokenizer
import torch

L = int(sys.argv[1])
r = torch.load(ROUTES)
tok = tokenizer()
print(f"layer {L} of 24: the 8 experts each token was sent to, strongest first (weights sum to 1)")
print(f"{'token':>10}   {'experts':<30}  top weight")
for t, (ids, w) in enumerate(zip(r["prompt_idx"][L - 1], r["prompt_w"][L - 1])):
    order = w.float().argsort(descending=True)
    name = repr(tok.decode([int(r["prompt_ids"][t])]))
    print(f"{name:>10}   {' '.join(f'{int(ids[o]):2d}' for o in order):<30}  {float(w[order[0]]):.2f}")
