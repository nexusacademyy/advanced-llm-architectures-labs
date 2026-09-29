"""rag/rerank_eval.py - hybrid top 20 re-ranked by the cross-encoder: what it adds, what it costs."""
import time, torch
from search import CHUNKS, hybrid, dense
from questions import load
from rerank import rerank, NAME

torch.set_num_threads(8)
QS = load(CHUNKS)
print(f"questions {len(QS)}   re-ranker {NAME}   torch threads {torch.get_num_threads()}\n")
print(f"{'pipeline':<20}{'words @1':>10}{'@10':>6}{'name @1':>10}{'@10':>6}{'all @1':>9}{'@10':>6}{'ms/q':>8}")
first = {}
runs = [("dense", lambda q: dense(q, 20)), ("hybrid", lambda q: hybrid(q, 20)),
        ("hybrid 20 + rerank", lambda q: rerank(q, hybrid(q, 20), CHUNKS, 20))]
for name, fn in runs:
    hit = {"words": [0, 0], "name": [0, 0]}
    t = time.perf_counter()
    for q in QS:
        top = fn(q["q"])
        first[name, q["q"]] = next((i + 1 for i, d in enumerate(top) if d in q["rel"]), 99)
        hit[q["kind"]][0] += top[0] in q["rel"]
        hit[q["kind"]][1] += bool(q["rel"] & set(top[:10]))
    ms = 1000 * (time.perf_counter() - t) / len(QS)
    w, n = hit["words"], hit["name"]
    print(f"{name:<20}{w[0]:>10}{w[1]:>6}{n[0]:>10}{n[1]:>6}{w[0] + n[0]:>9}{w[1] + n[1]:>6}{ms:>8.1f}")
moves = [first["hybrid 20 + rerank", q["q"]] - first["hybrid", q["q"]] for q in QS]
print(f"\nre-ranking vs hybrid, rank of the answer: moved up {sum(m < 0 for m in moves)}, "
      f"moved down {sum(m > 0 for m in moves)}, unchanged {sum(m == 0 for m in moves)}")
