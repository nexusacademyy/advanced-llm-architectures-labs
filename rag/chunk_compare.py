"""rag/chunk_compare.py - the three chunkers on the same corpus, measured."""
import json, re, statistics, sys
sys.path.insert(0, "rag")
from chunkers import STRATEGIES, SIZE, OVERLAP

docs = [json.loads(l) for l in open("data/rag/pydocs.jsonl")]
corpus = sum(len(d["text"]) for d in docs)
# an entry = its heading line plus the first sentence of its docstring
ENTRY = re.compile(r"^## (\S+?)\(.*?\n\n(.+?[.!?])(?:\s|$)", re.M | re.S)
entries = [(d["id"], m.group(0).split("\n")[0], m.group(2).split("\n")[0]) for d in docs
           for m in ENTRY.finditer(d["text"])]
print(f"corpus: {len(docs)} documents, {corpus:,} characters, {len(entries):,} entries with a first sentence")
print(f"size {SIZE} characters, overlap {OVERLAP} for fixed-100 only\n")
print(f"{'strategy':<11}{'chunks':>8}{'mean':>7}{'max':>6}{'stored':>9}{'mid-word':>10}{'mid-sentence':>14}{'entries whole':>16}")
for name, cut in STRATEGIES.items():
    chunks, whole = [], 0
    for d in docs:
        cs = cut(d["text"])
        chunks += cs
        for doc_id, head, first in (e for e in entries if e[0] == d["id"]):
            whole += any(head in c and first in c for c in cs)
    lens = [len(c) for c in chunks]
    midw = sum(1 for c in chunks if c[-1:].isalnum()) / len(chunks)
    mids = sum(1 for c in chunks if not re.search(r"[.!?:)\]`]\s*$", c)) / len(chunks)
    print(f"{name:<11}{len(chunks):>8,}{statistics.mean(lens):>7.0f}{max(lens):>6}{sum(lens) / corpus:>8.2f}x"
          f"{100 * midw:>9.1f}%{100 * mids:>13.1f}%{whole:>9,} {100 * whole / len(entries):>5.1f}%")
    with open(f"data/rag/chunks-{name}.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
