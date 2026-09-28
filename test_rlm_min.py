"""test_rlm_min.py - the loop's plumbing with test doubles, before any model is involved.
We write the root's replies ourselves; the sub-model is a stub that reports what it was sent."""
from rlm_min import rlm, metadata

context = "\n".join(f"line {i:05d}: nothing to see here" for i in range(20000))
context = context.replace("line 13579: nothing to see here", "line 13579: the answer is 42")

replies = iter([
    "Let me look.\n```repl\nhits = [l for l in context.splitlines() if 'answer' in l]\n"
    "print(len(hits), hits[:1])\n```",
    "```repl\nreply = llm_query('Extract the number: ' + hits[0])\nprint(reply)\n```",
    "```repl\nprint(context)\n```",
    "```repl\nprint(undefined_name)\n```",
    "FINAL_VAR(reply)",
])
sub_calls = []

def root(msgs):
    return next(replies)

def stub_sub(prompt):
    sub_calls.append(prompt)
    return f"<stub got {len(prompt)} chars>"

print(metadata(context))
print()
answer, turns, seen = rlm("What is the answer?", context, root, stub_sub)
print()
print(f"answer {answer!r}   turns {turns}   sub-calls {len(sub_calls)}")
print(f"context {len(context):,} chars   root was sent {seen:,} chars in total")
