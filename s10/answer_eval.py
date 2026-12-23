"""rag/answer_eval.py - every third labelled question, retrieve then generate, checked twice:
faithful to the sources it cites (faith.py), and right (names the labelled entry in full)."""
import json, sys, time
from search import CHUNKS
from questions import load
from answer import ask, MODEL, K
from faith import check

QS = load(CHUNKS)[::3]
ROWS = ["GROUNDED", "UNSUPPORTED", "NO CITATION", "BAD CITATION", "REFUSED"]
t0, out = time.time(), []
for n, q in enumerate(QS, start=1):
    r = ask(q["q"])
    v, why = check(r["answer"], [CHUNKS[i] for i in r["ids"]])
    r.update(verdict=v, why=why, hit=bool(q["rel"] & set(r["ids"])), names=q["names"],
             correct=any(x in r["answer"] for x in q["names"]))
    out.append(r)
    print(f"{n:2d} {v:12s} {'hit ' if r['hit'] else 'miss'} {'right' if r['correct'] else '-    '}"
          f" {q['q'][:60]}", flush=True)
json.dump(out, open("data/rag/answer-eval.json", "w"), indent=1)

print(f"questions {len(QS)} (every third of 60)   model {MODEL}   sources: dense top {K}")
print(f"answer's chunk among the sources: {sum(r['hit'] for r in out)} of {len(out)}")
print(f"{'verdict':14s}{'sources hold it':>18s}{'sources miss it':>18s}{'names the entry':>18s}")
for v in ROWS:
    rs = [r for r in out if r["verdict"] == v]
    print(f"{v:14s}{sum(r['hit'] for r in rs):>18d}{sum(not r['hit'] for r in rs):>18d}"
          f"{sum(r['correct'] for r in rs):>18d}")
print(f"right answers: {sum(r['correct'] for r in out)} of {len(out)}   "
      f"right AND grounded: {sum(r['correct'] and r['verdict'] == 'GROUNDED' for r in out)}")
print(f"wall {time.time() - t0:.0f} s, {sum(r['prompt_tokens'] for r in out):,} prompt tokens")
