"""rag/hybrid_eval.py - lexical, dense and RRF hybrid on the labelled questions: found at 1, found in 10."""
import time, torch
from search import CHUNKS, lexical, dense, hybrid
from questions import load

torch.set_num_threads(8)
QS = load(CHUNKS)
print(f"questions {len(QS)}  ({sum(q['kind'] == 'words' for q in QS)} in plain words, "
      f"{sum(q['kind'] == 'name' for q in QS)} by name)   chunks {len(CHUNKS):,}   RRF k 60, depth 50\n")
print(f"{'retriever':<10}{'words @1':>10}{'@10':>6}{'name @1':>10}{'@10':>6}{'all @1':>9}{'@10':>6}{'ms/q':>8}")
for name, fn in [("lexical", lexical), ("dense", dense), ("hybrid", hybrid)]:
    hit = {"words": [0, 0], "name": [0, 0]}
    t = time.perf_counter()
    for q in QS:
        top = fn(q["q"], 10)
        hit[q["kind"]][0] += top[0] in q["rel"]
        hit[q["kind"]][1] += bool(q["rel"] & set(top))
    ms = 1000 * (time.perf_counter() - t) / len(QS)
    w, n = hit["words"], hit["name"]
    print(f"{name:<10}{w[0]:>10}{w[1]:>6}{n[0]:>10}{n[1]:>6}{w[0] + n[0]:>9}{w[1] + n[1]:>6}{ms:>8.1f}")
