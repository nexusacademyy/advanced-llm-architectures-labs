"""rag/questions.py - the labelled question set: which chunks answer which question."""
import re


def load(chunks, path="rag/questions.tsv"):
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        q, kind, names = line.rstrip("\n").split("\t")
        pat = re.compile("|".join(r"^## " + re.escape(n) + r"(\(|$)" for n in names.split()), re.M)
        rel = {i for i, c in enumerate(chunks) if pat.search(c)}
        out.append({"q": q, "names": names.split(), "rel": rel, "kind": kind})
    return out
