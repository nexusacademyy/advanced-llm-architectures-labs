"""speed.py MODEL [--threads N] [--prompts 64,256,1024] - time to first token, decode speed, peak RSS.
Greedy, batch 1. Per prompt length: one warm-up call excluded, five timed repeats, median (min-max)."""
import argparse, statistics, time
from common import load, val_text, rss_mib
import torch
from transformers import LogitsProcessor, LogitsProcessorList

NEW, REPEATS = 32, 5


class Clock(LogitsProcessor):
    """Called once per generated token, right after that token's forward pass: a timestamp per token."""
    def __init__(self):
        self.t = []

    def __call__(self, ids, scores):
        self.t.append(time.perf_counter())
        return scores


def call(model, tok, x):
    clock = Clock()
    t0 = time.perf_counter()
    model.generate(x, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False,
                   pad_token_id=tok.eos_token_id, logits_processor=LogitsProcessorList([clock]))
    ttft = clock.t[0] - t0                           # prefill of the whole prompt + first token
    decode = (NEW - 1) / (clock.t[-1] - clock.t[0])  # the other 31 tokens, one at a time
    return ttft * 1000, decode


def spread(v, f):
    return f"{f(statistics.median(v))} ({f(min(v))}-{f(max(v))})"


ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--prompts", default="64,256,1024")
a = ap.parse_args()
tok, model, secs = load(a.model, a.threads)
ids = tok(val_text(8000), return_tensors="pt")["input_ids"]
print(f"{a.model}  threads {torch.get_num_threads()}  load {secs:.1f} s  {NEW} new tokens  "
      f"warm-up 1 excluded  repeats {REPEATS}")
with torch.no_grad():
    for n, p in enumerate(int(s) for s in a.prompts.split(",")):
        x = ids[:, :p]
        first = call(model, tok, x)                  # warm-up: excluded from the row
        runs = [call(model, tok, x) for _ in range(REPEATS)]
        if n == 0:
            print(f"  first call ever: TTFT {first[0]:,.0f} ms   (excluded)")
        print(f"  prompt {p:>5}   TTFT ms {spread([r[0] for r in runs], lambda v: f'{v:,.0f}'):<20} "
              f"decode tok/s {spread([r[1] for r in runs], lambda v: f'{v:.1f}')}")
print(f"  peak RSS {rss_mib():,.0f} MiB")
