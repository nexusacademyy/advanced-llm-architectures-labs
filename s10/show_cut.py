"""rag/show_cut.py NAME - where each chunker put one entry's heading and its first sentence."""
import json, re, sys
sys.path.insert(0, "rag")
from chunkers import STRATEGIES

name = sys.argv[1]
doc = next(json.loads(l) for l in open("data/rag/pydocs.jsonl") if json.loads(l)["id"] == name.rsplit(".", 1)[0])
m = re.search(rf"^## {re.escape(name)}\(.*?\n\n(.+?[.!?])(?:\s|$)", doc["text"], re.M | re.S)
head, first = m.group(0).split("\n")[0], m.group(1).split("\n")[0]
print(f"heading:        {head[:80]}")
print(f"first sentence: {first[:80]}\n")
for sname, cut in STRATEGIES.items():
    cs = cut(doc["text"])
    k = next(k for k in range(len(head), 0, -1) if any(head[:k] in c for c in cs))
    h = next(i for i, c in enumerate(cs) if head[:k] in c)      # the chunk holding the heading's start
    s = next((i for i, c in enumerate(cs) if first in c), None)
    tail = cs[h][-36:].replace("\n", " | ")
    verdict = "together" if s == h and head in cs[h] else f"split: heading {h}, sentence {s}"
    print(f"{sname:<10} chunk {h:>2} ends ...{tail:<36}  {verdict}")
