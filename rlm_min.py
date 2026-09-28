"""rlm_min.py - a minimal Recursive Language Model loop (meaning three: an inference scaffold).
The long prompt lives in a Python REPL as the variable `context`; the root model only ever
sees metadata about it, writes code to read it, and may call llm_query() on slices."""
import contextlib, io, json, os, re, urllib.request

BASE = os.environ.get("RLM_BASE", "http://ra-ollama:11434/v1")

SYSTEM = """You answer a query about a long text that you cannot see.
The text is stored in a Python REPL as the string variable `context`.
To inspect it, write Python in a ```repl code block; you will be shown what it prints.
Printed output is cut at 400 chars, so search the text instead of printing it. For example:
```repl
for line in context.splitlines():
    if "some word" in line.lower():
        print(line)
```
In the REPL, llm_query(prompt) sends a prompt to another language model and returns its reply.
Use llm_query only on short slices of context, never on the whole text.
When you know the answer, reply with one line: FINAL(your answer)"""

CODE = re.compile(r"```repl\n(.*?)```", re.S)
FINAL = re.compile(r"^FINAL\((.*)\)\s*$", re.M)
FINAL_VAR = re.compile(r"^FINAL_VAR\((\w+)\)\s*$", re.M)


def chat(model, messages, max_tokens=512):
    """One call to an OpenAI-compatible /chat/completions endpoint, standard library only."""
    body = json.dumps({"model": model, "messages": messages, "temperature": 0,
                       "seed": 1337, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", body,
                                 {"Content-Type": "application/json",
                                  "Authorization": "Bearer ollama"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["choices"][0]["message"]["content"]


class REPL:
    """A persistent namespace: variables survive from one turn to the next."""
    def __init__(self, context, llm_query):
        self.ns = {"context": context, "llm_query": llm_query}

    def run(self, code, limit=400):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(code, self.ns)
        except Exception as e:
            buf.write(f"{type(e).__name__}: {e}\n")
        out = buf.getvalue()
        if len(out) > limit:          # the root sees a bounded slice of stdout, never all of it
            out = out[:limit] + f"...[{len(out) - limit} more chars cut]\n"
        return out


def metadata(context):
    n = context.count("\n") + 1
    return (f"`context` is a str of {len(context):,} chars in {n:,} lines.\n"
            f"Its first 60 chars: {context[:60]!r}")


def rlm(query, context, root, llm_query, max_turns=6, log=print):
    repl = REPL(context, llm_query)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": metadata(context) + "\n\nQuery: " + query}]
    seen, ran = 0, 0
    for turn in range(1, max_turns + 1):
        seen += sum(len(m["content"]) for m in msgs)
        reply = root(msgs)
        msgs.append({"role": "assistant", "content": reply})
        blocks = CODE.findall(reply)
        if not blocks:                # FINAL counts only in a reply that runs no code
            m, v = FINAL.search(reply), FINAL_VAR.search(reply)
            if (m or v) and ran == 0:     # an answer before reading anything is a guess
                log(f"turn {turn}  FINAL refused, no code has run yet: {reply.strip()[:50]!r}")
                msgs.append({"role": "user", "content": "You have not read `context` yet, "
                             "so you cannot know. Write a ```repl block first."})
                continue
            if m or v:
                answer = m.group(1) if m else str(repl.ns.get(v.group(1)))
                log(f"turn {turn}  FINAL -> {answer!r}")
                return answer, turn, seen
            log(f"turn {turn}  no code and no FINAL: {reply.strip()[:70]!r}")
            msgs.append({"role": "user", "content": "Write a ```repl block or reply FINAL(...)."})
            continue
        for code in blocks:
            log(f"turn {turn}  code:")
            for line in code.rstrip().splitlines():
                log(f"   | {line[:88]}")
            out = repl.run(code)
            ran += 1
            log(f"   stdout {len(out)} chars: {out.strip()[:66]!r}")
            msgs.append({"role": "user", "content": "REPL output:\n" + out})
    log(f"stopped after {max_turns} turns without FINAL")
    return None, max_turns, seen
