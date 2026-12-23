"""run_needle.py - the hand-built RLM on the needle task, with a local root and sub-model."""
import sys, time
from rlm_min import chat, rlm
from needle import haystack, QUERY, EXPECTED

ROOT = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-coder:7b"
SUB = sys.argv[2] if len(sys.argv) > 2 else "qwen2.5-coder:1.5b"
calls = {"root": 0, "sub": 0}


def root(msgs):
    calls["root"] += 1
    return chat(ROOT, msgs)


def llm_query(prompt):
    calls["sub"] += 1
    reply = chat(SUB, [{"role": "user", "content": prompt}], max_tokens=64)
    print(f"   llm_query #{calls['sub']}: sent {len(prompt)} chars, got {reply.strip()[:50]!r}")
    return reply


context, at = haystack()
print(f"root {ROOT}   sub {SUB}   query: {QUERY}")
t0 = time.time()
answer, turns, seen = rlm(QUERY, context, root, llm_query)
dt = time.time() - t0
print()
print(f"answer {answer!r}   expected {EXPECTED!r}   correct {EXPECTED in (answer or '')}")
print(f"root calls {calls['root']}   sub calls {calls['sub']}   wall {dt:.0f} s")
print(f"context {len(context):,} chars   root was sent {seen:,} chars in total")
