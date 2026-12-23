"""agg.py - one call to Ollama's native /api/chat, which (unlike /v1) lets us set num_ctx and
returns how many prompt tokens the model actually evaluated."""
import json, time, urllib.request

BASE = "http://ra-ollama:11434"


def ask(model, prompt, num_ctx=4096, max_tokens=512):
    body = json.dumps({"model": model, "stream": False,
                       "messages": [{"role": "user", "content": prompt}],
                       "options": {"temperature": 0, "seed": 1337, "num_ctx": num_ctx,
                                   "num_predict": max_tokens}}).encode()
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(BASE + "/api/chat", body), timeout=900) as r:
        d = json.load(r)
    return d["message"]["content"], d.get("prompt_eval_count", 0), time.time() - t
