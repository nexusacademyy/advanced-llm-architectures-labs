"""tok_len.py - how many chunks each model would silently truncate."""
import json, os, statistics
os.environ["HF_HUB_OFFLINE"] = "1"
import sys; sys.path.insert(0, "rag")
from embed import MODELS, CHUNKS, load

chunks = [json.loads(l) for l in open(CHUNKS)]
print(f"{len(chunks):,} chunks of at most 800 characters (headings strategy)\n")
print(f"{'model':<40}{'median':>8}{'p95':>6}{'max':>6}{'limit':>7}{'truncated':>11}")
for key, mid in MODELS.items():
    m = load(key)
    n = [len(m.tokenizer(c, truncation=False)["input_ids"]) for c in chunks]
    lim = m.max_seq_length
    over = [x for x in n if x > lim]
    p95 = sorted(n)[int(0.95 * len(n))]
    print(f"{mid:<40}{statistics.median(n):>8.0f}{p95:>6}{max(n):>6}{lim:>7}{len(over):>6} {100 * len(over) / len(n):.1f}%")
    if over:
        print(f"{'':<40}tokens past the limit are dropped: {sum(x - lim for x in over):,} in total")
