"""rag/three_set.py - one question set, one text per question, for three ways of reading it.
Each text is the chunk that answers the question plus fifteen chunks either side of it;
the _cut copy is the same text with the answering chunk deleted."""
import json
import numpy as np
from search import CHUNKS, E, MODEL
from embed import encode
from questions import load

PICK = [1, 5, 9, 13, 17]            # every fourth of lab ninety-four's twenty questions
ASK = ("Which Python standard library function, class or method does this: {q}? "
       "Name it in full, like module.name.")
QS = load(CHUNKS)[::3]
out = []
for n in PICK:
    q = QS[n - 1]
    c = min(q["rel"])
    s = {"n": n, "q": q["q"], "ask": ASK.format(q=q["q"]), "names": q["names"]}
    text = list(range(c - 15, c + 16))
    for tag, ids in [("", text), ("_cut", [i for i in text if i != c])]:
        sims = E[ids] @ encode(MODEL, [q["q"]])[0]     # dense retrieval INSIDE the same text
        s["top4" + tag] = [ids[i] for i in np.argsort(-sims)[:4]]
        s["context" + tag] = "\n\n".join(CHUNKS[i] for i in ids)
    out.append(s)
    print(f"{n:2d} {q['q'][:36]:36s} text {len(s['context']):,}  top 4 holds it: {c in s['top4']}"
          f"  cut {len(s['context_cut']):,}")
json.dump(out, open("data/rag/three-set.json", "w"), indent=1)
print(f"whole corpus {sum(len(c) for c in CHUNKS):,} chars in {len(CHUNKS):,} chunks")
