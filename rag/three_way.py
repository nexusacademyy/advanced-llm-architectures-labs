"""rag/three_way.py rag|long [cut] [N] - two of the three readers, on the host, same model, same question.
rag : the four chunks dense retrieval picks from the text   long : the whole text in the prompt"""
import json, sys, time, urllib.request
from answer import server

MODEL = "qwen2.5-coder:7b"
SYSTEM = "Answer from the text you are given. Name the exact function, class or method in full."


def ask(text, question, ctx):
    body = {"model": MODEL, "stream": False, "keep_alive": "30m",
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Text:\n\n{text}\n\nQuestion: {question}"}],
            "options": {"temperature": 0, "seed": 1337, "num_ctx": ctx, "num_predict": 160}}
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(server(), json.dumps(body).encode()),
                                timeout=1800) as r:
        d = json.load(r)
    return d["message"]["content"].strip(), d["prompt_eval_count"], time.time() - t


arm, cut = sys.argv[1], "_cut" if "cut" in sys.argv else ""
only = int(sys.argv[-1]) if sys.argv[-1].isdigit() else None
chunks = [json.loads(l) for l in open("data/rag/chunks-headings.jsonl")]
rows = []
for s in json.load(open("data/rag/three-set.json")):
    if only and s["n"] != only:
        continue
    if arm == "rag":
        text, ctx = "\n\n".join(chunks[i] for i in s["top4" + cut]), 4096
    else:
        text, ctx = s["context" + cut], 8192
    answer, ptok, wall = ask(text, s["ask"], ctx)
    right = any(x in answer for x in s["names"])
    rows.append({"n": s["n"], "answer": answer, "right": right, "prompt_tokens": ptok,
                 "calls": 1, "wall": wall})
    print(f"{s['n']:2d} {arm + cut:8s} sent {len(text):6,} chars  prompt tokens {ptok:5,}  wall {wall:5.1f} s  "
          f"{'right' if right else 'WRONG'}  {answer.splitlines()[0][:30]!r}", flush=True)
if only is None:
    json.dump(rows, open(f"data/rag/three-{arm}{cut}.json", "w"), indent=1)
