"""onepass.py - the whole document in ONE prompt; the model must judge and count in its head."""
import re, sys
from agg import ask
from tickets import tickets, QUERY

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-coder:7b"
CTX = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
doc, truth = tickets()
prompt = doc + "\n\n" + QUERY + " Reply with one number only."
reply, seen, dt = ask(MODEL, prompt, num_ctx=CTX)
m = re.search(r"\d+", reply)
print(f"one prompt   model {MODEL}   num_ctx {CTX}   prompt {len(prompt):,} chars")
print(f"tokens the model evaluated: {seen:,}")
print(f"reply {reply.strip()[:60]!r}")
print(f"answer {m.group() if m else None}   true {truth.count('billing')}   wall {dt:.0f} s")
