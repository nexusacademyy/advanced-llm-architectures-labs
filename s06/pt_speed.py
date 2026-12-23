"""pt_speed.py MODEL - greedy generation speed: one warm-up, three timed repeats, batch 1."""
import statistics, sys, time
import torch
from pt_common import load, val_text, rss_mib

NEW = 64
name = sys.argv[1]
tok, model, secs = load(name)
x = tok(val_text(400), return_tensors="pt")["input_ids"][:, :32]
kw = dict(max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, pad_token_id=tok.eos_token_id)
with torch.no_grad():
    model.generate(x, **kw)                                  # warm-up, excluded
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        model.generate(x, **kw)
        runs.append(NEW / (time.perf_counter() - t0))
print(f"{name}: load {secs:.1f} s   prompt 32 tokens   {NEW} new tokens, greedy, batch 1, threads {torch.get_num_threads()}")
print(f"{name}: " + "  ".join(f"{r:.1f}" for r in runs) + f"  tok/s   median {statistics.median(runs):.1f}   peak RSS {rss_mib():,.0f} MiB")
