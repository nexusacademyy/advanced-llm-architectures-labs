"""rag/rlm_arm.py [cut] - the third reader: lab thirty-four's rlm_min loop, the text held in a REPL.
Runs in the throwaway container (repl.sh): the model's code never executes on the host."""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlm_min import BASE, rlm

ROOT, SUB = "qwen2.5-coder:7b", "qwen2.5-coder:1.5b"
use = {"calls": 0, "prompt_tokens": 0, "reads": 0, "found": 0}


def chat(model, messages, max_tokens=512):
    body = json.dumps({"model": model, "messages": messages, "temperature": 0,
                       "seed": 1337, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", body,
                                 {"Content-Type": "application/json", "Authorization": "Bearer ollama"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    use["calls"] += 1
    use["prompt_tokens"] += d["usage"]["prompt_tokens"]
    return d["choices"][0]["message"]["content"]


cut = "_cut" if "cut" in sys.argv else ""
rows = []


def log(line):
    print(line, flush=True)
    if line.startswith("   stdout "):         # one REPL run: did the code find anything?
        use["reads"] += 1
        use["found"] += not line.startswith("   stdout 0 chars")

for s in json.load(open("data/rag/three-set.json")):
    use.update(calls=0, prompt_tokens=0, reads=0, found=0)
    t = time.time()
    print(f"-- question {s['n']}: {s['q']}", flush=True)
    answer, turns, seen = rlm(s["ask"], s["context" + cut], lambda m: chat(ROOT, m),
                              lambda p: chat(SUB, [{"role": "user", "content": p}], 64),
                              log=log)
    wall = time.time() - t
    right = any(x in (answer or "") for x in s["names"])
    rows.append({"n": s["n"], "answer": answer, "right": right, "prompt_tokens": use["prompt_tokens"],
                 "calls": use["calls"], "wall": wall, "reads": use["reads"], "found": use["found"]})
    print(f"{s['n']:2d} {'rlm' + cut:8s} calls {use['calls']}  prompt tokens {use['prompt_tokens']:5,}  "
          f"wall {wall:5.1f} s  found text {use['found']}/{use['reads']}  "
          f"{'right' if right else 'WRONG'}  {str(answer)[:30]!r}", flush=True)
json.dump(rows, open(f"data/rag/three-rlm{cut}.json", "w"), indent=1)
