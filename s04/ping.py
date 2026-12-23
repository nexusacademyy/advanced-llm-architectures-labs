"""ping.py - the OpenAI-compatible endpoint, asked twice with the standard library only."""
import json, time, urllib.request

BASE = "http://ra-ollama:11434/v1"
with urllib.request.urlopen(BASE + "/models") as r:
    print("GET /v1/models ->", sorted(m["id"] for m in json.load(r)["data"]))

for attempt in ("first call ", "second call"):
    body = json.dumps({"model": "qwen2.5-coder:7b", "temperature": 0, "seed": 1337,
                       "max_tokens": 40, "messages": [{"role": "user", "content":
                       "In one sentence: what does a Python REPL do?"}]}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", body,
                                 {"Content-Type": "application/json",
                                  "Authorization": "Bearer ollama"})
    t0 = time.time()
    with urllib.request.urlopen(req) as r:
        out = json.load(r)
    dt, u = time.time() - t0, out["usage"]
    print(f"{attempt}: {dt:5.1f} s   prompt {u['prompt_tokens']} tokens   "
          f"completion {u['completion_tokens']} tokens   {u['completion_tokens'] / dt:4.1f} tok/s overall")
print("reply:", out["choices"][0]["message"]["content"].strip()[:90])
