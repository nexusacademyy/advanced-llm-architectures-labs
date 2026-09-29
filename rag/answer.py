"""rag/answer.py - retrieve, then generate: a local model answers from numbered sources."""
import json, subprocess, sys, textwrap, time, urllib.request
from search import CHUNKS, dense
from faith import check

MODEL, K = "qwen2.5-coder:7b", 4
SYSTEM = ("Answer the question using only the numbered sources below. End every sentence "
          "with the number of the source it comes from, like [2]. Name the exact function "
          "or class. If the sources do not answer the question, reply exactly: NOT IN SOURCES")


def server():
    # no published port: the host reaches ra-ollama on its internal network address
    fmt = "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}"
    ip = subprocess.run(["docker", "inspect", "-f", fmt, "ra-ollama"],
                        capture_output=True, text=True).stdout.strip()
    return f"http://{ip}:11434/api/chat"


def ask(q, k=K, model=MODEL):
    ids = dense(q, k)
    sources = "\n\n".join(f"[{n}] {CHUNKS[i]}" for n, i in enumerate(ids, start=1))
    body = {"model": model, "stream": False, "keep_alive": "30m",
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {q}"}],
            "options": {"temperature": 0, "seed": 1337, "num_ctx": 4096, "num_predict": 160}}
    t = time.time()
    req = urllib.request.Request(server(), json.dumps(body).encode())
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return {"q": q, "ids": ids, "answer": d["message"]["content"].strip(),
            "wall": time.time() - t,
            "prompt_tokens": d["prompt_eval_count"], "answer_tokens": d["eval_count"]}


def show(r):
    print(f"question: {r['q']}")
    print(f"model {MODEL}   sources: dense top {len(r['ids'])}   temperature 0, seed 1337")
    for n, i in enumerate(r["ids"], start=1):
        print(f"  [{n}] {CHUNKS[i].splitlines()[0][:78]}")
    print("answer:")
    for line in textwrap.wrap(r["answer"], 92) or [""]:
        print("  " + line)
    print(f"tokens: prompt {r['prompt_tokens']}, answer {r['answer_tokens']}"
          f"   wall {r['wall']:.1f} s")
    verdict, why = check(r["answer"], [CHUNKS[i] for i in r["ids"]])
    print(f"check: {verdict}   {why}")


if __name__ == "__main__":
    show(ask(" ".join(sys.argv[1:])))
