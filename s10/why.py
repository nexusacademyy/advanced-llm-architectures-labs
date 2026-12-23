"""why.py - one question through both rankers and the fusion: where the right chunk lands, and why."""
import sys, torch
sys.path.insert(0, "rag")
from search import CHUNKS, lexical, dense, hybrid
from questions import load

torch.set_num_threads(8)
q = sys.argv[1]
item = next(x for x in load(CHUNKS) if x["q"] == q)
lex, den, hyb = lexical(q, 50), dense(q, 50), hybrid(q, 50)
rank = lambda lst: next((i + 1 for i, d in enumerate(lst) if d in item["rel"]), None)
head = lambda lst, r: CHUNKS[lst[r]].split("\n")[0][:44] if r < len(lst) else "(no other chunk has these words)"
print(f"question: {q}\nlabelled answer: {' '.join(item['names'])}\n")
print(f"{'rank':<6}{'lexical (BM25)':<46}{'dense (bge)':<46}")
for r in range(3):
    print(f"{r + 1:<6}{head(lex, r):<46}{head(den, r):<46}")
a, b = rank(lex), rank(den)
parts = [f"1/(60+{x}) = {1 / (60 + x):.4f}" for x in (a, b) if x]
print(f"\nanswer's rank: lexical {a or 'not in top 50'}, dense {b or 'not in top 50'}")
print(f"RRF score: {' + '.join(parts)}" + (f" = {sum(1 / (60 + x) for x in (a, b) if x):.4f}" if len(parts) > 1 else ""))
print(f"hybrid rank: {rank(hyb) or 'not in top 50'}   (hybrid top 1: {head(hyb, 0)})")
