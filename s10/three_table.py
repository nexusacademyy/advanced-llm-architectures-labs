"""rag/three_table.py - the three readers side by side, from the six runs' own records."""
import json


def load(name):
    return {r["n"]: r for r in json.load(open(f"data/rag/three-{name}.json"))}


S = {s["n"]: s for s in json.load(open("data/rag/three-set.json"))}
print(f"{len(S)} questions   model qwen2.5-coder:7b on this CPU   temperature 0, seed 1337")
print(f"{'reader':13s}{'right':>7s}{'right, answer deleted':>23s}{'calls':>7s}"
      f"{'prompt tokens':>15s}{'wall s':>8s}")
for arm, name in [("rag", "rag top 4"), ("long", "long prompt"), ("rlm", "rlm")]:
    R, C = load(arm), load(arm + "_cut")
    print(f"{name:13s}{sum(r['right'] for r in R.values()):>5d}/{len(R)}"
          f"{sum(r['right'] for r in C.values()):>21d}/{len(C)}{sum(r['calls'] for r in R.values()):>7d}"
          f"{sum(r['prompt_tokens'] for r in R.values()):>15,}{sum(r['wall'] for r in R.values()):>8.0f}")
R = load("rlm")
print(f"rlm code runs that found any text: {sum(r['found'] for r in R.values())} of "
      f"{sum(r['reads'] for r in R.values())}")
print("the answers with the answering chunk deleted from the text:")
print(f"  no.  {'rag top 4':31s}{'long prompt':31s}rlm")
for n in S:
    a = [str(load(x + "_cut")[n]["answer"]).splitlines()[0][:30] for x in ["rag", "long", "rlm"]]
    print(f"  {n:3d}  {a[0]:31s}{a[1]:31s}{a[2]}")
