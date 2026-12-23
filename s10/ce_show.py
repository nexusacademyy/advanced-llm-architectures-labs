"""ce_show.py - one question: the hybrid top 5 and where the cross-encoder puts each of them."""
import sys, torch
sys.path.insert(0, "rag")
from search import CHUNKS, hybrid
from questions import load
from rerank import CE

torch.set_num_threads(8)
q = sys.argv[1]
item = next(x for x in load(CHUNKS) if x["q"] == q)
cand = hybrid(q, 20)
s = CE.predict([(q, CHUNKS[i]) for i in cand], batch_size=32)
new = sorted(range(len(cand)), key=lambda j: -s[j])
print(f"question: {q}\nlabelled answer: {' '.join(item['names'])}\n")
print(f"{'hybrid':>6}{'rerank':>8}{'score':>8}  chunk")
ans = {j for j in range(len(cand)) if cand[j] in item["rel"]}
for j in sorted(set(range(5)) | ans | set(new[:3])):
    mark = "  <- answer" if j in ans else ""
    print(f"{j + 1:>6}{new.index(j) + 1:>8}{s[j]:>8.2f}  {CHUNKS[cand[j]].split(chr(10))[0][:58]}{mark}")
