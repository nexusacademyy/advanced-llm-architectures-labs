"""labels.py - check the labelled set before trusting any score computed on it."""
import json, re, sys
sys.path.insert(0, "rag")
from questions import load

CHUNKS = [json.loads(l) for l in open("data/rag/chunks-headings.jsonl")]
QS = load(CHUNKS)
kinds = {k: sum(q["kind"] == k for q in QS) for k in ("words", "name")}
print(f"questions {len(QS)}: {kinds['words']} in plain words, {kinds['name']} by name")
print(f"answer names {sum(len(q['names']) for q in QS)}, every one found in a chunk heading: "
      f"{all(q['rel'] for q in QS)}   relevant chunks {sum(len(q['rel']) for q in QS)}")
print(f"questions with more than one right chunk: {sum(len(q['rel']) > 1 for q in QS)}")
leak = [q for q in QS if q["kind"] == "words"
        and set(re.findall(r"[a-z0-9]+", q["q"].lower())) & {w for n in q["names"] for w in re.findall(r"[a-z0-9]+", n.split(".")[-1].lower())}]
print(f"plain-words questions that repeat a word of their answer's own name: {len(leak)} of {kinds['words']}")
for q in leak:
    print(f"   {q['q'][:56]:<58}{' '.join(q['names'])[:36]}")
