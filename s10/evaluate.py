"""rag/evaluate.py [--rerank] - every retriever scored on the labelled set, with a bootstrap interval."""
import random, sys, torch
from search import CHUNKS, lexical, dense, hybrid
from questions import load
from metrics import recall_at, reciprocal_rank, ndcg_at

torch.set_num_threads(8)
QS = load(CHUNKS)
runs = [("lexical", lambda q: lexical(q, 20)), ("dense", lambda q: dense(q, 20)), ("hybrid", lambda q: hybrid(q, 20))]
if "--rerank" in sys.argv:
    from rerank import rerank
    runs.append(("hybrid+rerank", lambda q: rerank(q, hybrid(q, 20), CHUNKS, 20)))
print(f"questions {len(QS)}   relevant chunks {sum(len(q['rel']) for q in QS)}   one question = "
      f"{100 / len(QS):.1f} points\n")
print(f"{'retriever':<15}{'recall@1':>9}{'recall@10':>10}{'MRR@10':>8}{'nDCG@10':>9}   nDCG 95% interval")
rng = random.Random(1337)
boot = [[rng.randrange(len(QS)) for _ in QS] for _ in range(2000)]   # same draws, every row
per = {}
for name, fn in runs:
    R = [(fn(q["q"]), q["rel"]) for q in QS]
    n = [ndcg_at(r, rel) for r, rel in R]
    per[name] = n
    means = sorted(sum(n[i] for i in b) / len(b) for b in boot)
    print(f"{name:<15}{sum(recall_at(r, rel, 1) for r, rel in R) / len(R):>9.3f}"
          f"{sum(recall_at(r, rel, 10) for r, rel in R) / len(R):>10.3f}"
          f"{sum(reciprocal_rank(r, rel) for r, rel in R) / len(R):>8.3f}{sum(n) / len(n):>9.3f}"
          f"   {means[50]:.3f} - {means[1949]:.3f}")
d = [a - b for a, b in zip(per["hybrid"], per["dense"])]
diffs = sorted(sum(d[i] for i in b) / len(b) for b in boot)
print(f"\nhybrid minus dense, nDCG@10: {sum(d) / len(d):+.3f}   95% interval {diffs[50]:+.3f} to {diffs[1949]:+.3f}")
print(f"questions: hybrid better {sum(x > 0 for x in d)}, worse {sum(x < 0 for x in d)}, same {sum(x == 0 for x in d)}")
