"""needle.py MODEL [--one LENGTH DEPTH] - plant one sentence in held-out stories, ask for it at the end.
Grid: haystack length (tokens) x needle depth (0 = first sentence, 1 = last). Three needles per cell,
greedy decoding, a hit = the five digits appear in the first eight generated tokens."""
import argparse, random, re, time
from common import load, val_text, rss_mib
import torch

LENGTHS, DEPTHS = (256, 512, 1024, 1536), (0.0, 0.25, 0.5, 0.75, 1.0)
CODES = ("48213", "90576", "31694")
QUESTION = "\n\nWhat is the secret number? The secret number is"


def haystack(tok, n_tokens):
    """Whole sentences of held-out stories until the token budget is reached."""
    sents = re.split(r"(?<=[.!?]) +", val_text(40000).replace("\n\n", " "))
    out = []
    for s in sents:
        if len(tok(" ".join(out + [s]))["input_ids"]) > n_tokens:
            break
        out.append(s)
    return out


def ask(model, tok, sents, depth, code):
    i = round(depth * len(sents))
    text = " ".join(sents[:i] + [f"The secret number is {code}."] + sents[i:]) + QUESTION
    x = tok(text, return_tensors="pt")["input_ids"]
    y = model.generate(x, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
    said = tok.decode(y[0, x.shape[1]:])
    return code in said, said, x.shape[1]


ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--one", nargs=2, type=float, metavar=("LENGTH", "DEPTH"))
a = ap.parse_args()
tok, model, _ = load(a.model)
t0 = time.perf_counter()
with torch.no_grad():
    if a.one:
        hit, said, n = ask(model, tok, haystack(tok, int(a.one[0])), a.one[1], CODES[0])
        print(f"{a.model}  prompt {n} tokens  needle at depth {a.one[1]:.2f}  secret {CODES[0]}")
        print(f"  model said: {said.strip()!r}   hit: {hit}   {time.perf_counter() - t0:.1f} s")
    else:
        print(f"{a.model}  {len(CODES)} needles per cell  greedy  hits out of {len(CODES)}")
        print("  length  " + "".join(f"  depth {d:.2f}" for d in DEPTHS) + "   row")
        total = 0
        for n in LENGTHS:
            sents = haystack(tok, n)
            row = [sum(ask(model, tok, sents, d, c)[0] for c in CODES) for d in DEPTHS]
            total += sum(row)
            print(f"  {n:>6}  " + "".join(f"  {h:>6} of 3" for h in row) + f"   {sum(row):>2} of 15", flush=True)
        print(f"  total {total} of {len(LENGTHS) * len(DEPTHS) * len(CODES)}   "
              f"{time.perf_counter() - t0:.0f} s   peak RSS {rss_mib():,.0f} MiB")
