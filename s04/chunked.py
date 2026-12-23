"""chunked.py - what an RLM root's code does for aggregation: split the text in the REPL, ask a
sub-call one narrow question per chunk, and let Python do the counting."""
import re, sys, time
from agg import ask
from tickets import tickets, QUERY

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-coder:7b"
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 30
ASK = ("Which of the tickets below are about billing: a charge, a payment, an invoice, "
       "a refund or a price?\nReply with the ticket numbers only, separated by spaces. "
       "Reply none if none.\n\n")
doc, truth = tickets()
lines = doc.splitlines()
found, sent, t0 = set(), 0, time.time()
for i in range(0, len(lines), SIZE):
    chunk = lines[i:i + SIZE]
    reply, _, dt = ask(MODEL, ASK + "\n".join(chunk), max_tokens=120)
    got = {int(n) for n in re.findall(r"\b(\d{1,3})\b", reply) if i < int(n) <= i + len(chunk)}
    found |= got
    sent += len(ASK) + len("\n".join(chunk))
    print(f"chunk {i // SIZE + 1}  tickets {i + 1:>3}-{i + len(chunk):<3}"
          f"  billing {len(got):>2}  {dt:4.1f} s")
true = {n for n in range(1, len(truth) + 1) if truth[n - 1] == "billing"}
print(f"sub-calls {-(-len(lines) // SIZE)}   chars sent {sent:,}   wall {time.time() - t0:.0f} s")
print(f"counted by Python: {len(found)}   true {len(true)}   "
      f"right {len(found & true)}   wrong {len(found - true)}   missed {len(true - found)}")
