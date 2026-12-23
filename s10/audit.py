"""audit.py - where the top result is NOT a labelled answer: a person reads these and decides."""
import sys, torch
sys.path.insert(0, "rag")
from search import CHUNKS, dense, hybrid
from questions import load

torch.set_num_threads(8)
n = 0
for q in load(CHUNKS):
    d, h = dense(q["q"], 1)[0], hybrid(q["q"], 1)[0]
    if d == h and d not in q["rel"]:
        n += 1
        print(f"{q['q'][:50]:<52}{CHUNKS[d].split(chr(10))[0].removeprefix("## ")[:40]}")
print(f"\n{n} questions where dense and hybrid agree on a top result that is not labelled")
