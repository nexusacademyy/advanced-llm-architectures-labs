"""ce_cost.py - what re-ranking costs per question as the candidate list grows (3 questions, median)."""
import statistics, sys, time, torch
sys.path.insert(0, "rag")
from search import CHUNKS, dense
from rerank import CE

torch.set_num_threads(8)
qs = ["copy a whole directory tree to a new place", "parse a JSON string into Python objects",
      "wait until all items in the queue have been processed"]
t = time.perf_counter(); [dense(q, 10) for q in qs]
print(f"dense search alone: {1000 * (time.perf_counter() - t) / 3:.0f} ms per question\n")
print(f"{'candidates':>10}{'ms per question':>17}{'ms per pair':>13}")
for n in (10, 20, 50, 100):
    ms = []
    for q in qs:
        cand = dense(q, n)
        t = time.perf_counter()
        CE.predict([(q, CHUNKS[i]) for i in cand], batch_size=32)
        ms.append(1000 * (time.perf_counter() - t))
    m = statistics.median(ms)
    print(f"{n:>10}{m:>17.0f}{m / n:>13.1f}")
