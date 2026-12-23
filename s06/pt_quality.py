"""pt_quality.py MODEL - loss on the same held-out text, same tokenizer, same windows."""
import math, sys, time
import torch
from pt_common import load, val_text, rss_mib

WIN, N_WIN = 512, 8
name = sys.argv[1]
tok, model, secs = load(name)
ids = tok(val_text(200_000), return_tensors="pt")["input_ids"][0]
chars_per_tok = 200_000 / len(ids)
nll, n, t0 = 0.0, 0, time.perf_counter()
with torch.no_grad():
    for w in range(N_WIN):
        x = ids[w * WIN:(w + 1) * WIN][None]
        logits = model(x).logits[0, :-1]
        nll += torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        n += WIN - 1
loss = nll / n
print(f"{name}: {N_WIN} windows of {WIN} tokens, {n:,} predictions, {time.perf_counter() - t0:.1f} s")
print(f"{name}: loss {loss:.4f} nats/token   ppl {math.exp(loss):.2f}   "
      f"{loss / math.log(2) / chars_per_tok:.4f} bits/char   peak RSS {rss_mib():,.0f} MiB")
