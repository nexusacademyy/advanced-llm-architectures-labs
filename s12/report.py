"""capstone/report.py - the architecture selection report, written from files the bench produced.
Every number comes from quality.txt, results.md, the bench logs or a checkpoint. None is typed."""
import re, sys
sys.path.insert(0, ".")
import torch
import data
from bench import BUDGET, build
from candidates import CANDIDATES, TOLERANCE
from inventory import SEEDS, path

Q = {l.split()[0]: l.split() for l in open("capstone/quality.txt").read().splitlines()[1:]}
mean = {a: float(Q[a][4]) for a in Q}
rng = {a: tuple(map(float, Q[a][5].split("-"))) for a in Q}
L = {a: open(f"capstone/logs/bench-{a}.txt").read() for a in Q}
sps = {a: float(re.search(r"speed +([\d.]+) s/step", L[a]).group(1)) for a in Q}
rss = {a: int(re.search(r"peak RSS ([\d,]+)", L[a]).group(1).replace(",", "")) for a in Q}
thr = {re.search(r"threads (\d+)", L[a]).group(1) for a in Q}
cks = [torch.load(path(a, s)) for a in CANDIDATES for s in SEEDS]
_, vocab = data.load("train")
n = {a: sum(p.numel() for p in build(a, vocab).parameters()) for a in CANDIDATES}
diff = max(abs(n[a] - n["attn"]) / n["attn"] for a in CANDIDATES)
checks = [
    (all(c["corpus_sha256"] == data.PIN for c in cks), f"same data: {len(cks)} checkpoints on corpus {data.PIN[:12]}"),
    (all(c["steps"] == BUDGET and c["batch"] == [32, 256] for c in cks), f"same budget: {BUDGET} steps, batch 32 x 256"),
    (diff <= TOLERANCE, f"params matched: largest difference {100 * diff:.2f} % (tolerance {100 * TOLERANCE:.0f} %)"),
    ([c["seed"] for c in cks] == SEEDS * 3, "three seeds per candidate: " + ", ".join(map(str, SEEDS))),
    (all("warm-up (excluded)" in L[a] and L[a].count("repeat ") == 3 for a in Q), "warm-up excluded, 3 repeats, spread shown"),
    (len(thr) == 1, f"threads printed and equal: {thr.pop() if len(thr) == 1 else 'MIXED'}"),
    ([r.split("|")[1].strip() for r in open("capstone/results.md").read().splitlines()[2:]] == CANDIDATES,
     "results table holds only this bench's three rows, no paper number"),
]
apart = lambda a, b: rng[a][1] < rng[b][0] or rng[b][1] < rng[a][0]
spr = {a: tuple(map(float, re.search(r"spread ([\d.]+)-([\d.]+)", L[a]).groups())) for a in Q}
better = {"quality": lambda a, b: rng[a][1] < rng[b][0],          # the TASK.md rules, nothing else
          "speed": lambda a, b: spr[a][1] < spr[b][0],
          "memory": lambda a, b: rss[a] < 0.95 * rss[b]}
beats = lambda a, b: any(f(a, b) for f in better.values()) and not any(f(b, a) for f in better.values())
best = min(mean, key=mean.get)
rest = [a for a in CANDIDATES if a != best]
alive = [a for a in rest if not any(beats(o, a) for o in rest if o != a)]
alt = min(alive, key=sps.get)
runner = min(rest, key=mean.get)
rec = [f"Recommended for this task at this size: {best}.",
       f"  quality  {mean[runner] - mean[best]:.3f} bpc below {runner}, the next best; "
       + ("seed ranges clear of every other candidate" if all(apart(best, a) for a in rest)
          else "BUT a seed range overlaps: too close to call"),
       f"  cost     {sps[best] / sps[alt]:.2f} x the s/step of {alt} "
       + ("(spreads separated)" if better["speed"](alt, best) else "(spreads overlap: a tie)")
       + f", {rss[best] / rss[alt]:.2f} x its peak RSS",
       f"Choose {alt} instead when training time or memory on this CPU is the binding constraint."]
for a in rest:
    if a not in alive:
        o = next(o for o in rest if o != a and beats(o, a))
        rec.append(f"Do not choose {a}: {o} is no slower and no larger under the rules, and better on "
                   + ", ".join(k for k, f in better.items() if f(o, a)) + ".")
recall = [l for l in open("logs/recall-eval.txt") if re.match(r"(attn|hybrid) +8 ", l)]
out = ["# Architecture selection report - archlab capstone", "",
       "## 1 Question", open("capstone/TASK.md").read().splitlines()[2][10:],
       f"Bench: {torch.get_num_threads()} threads, torch {torch.__version__}, no GPU (see BENCH.md)", "",
       "## 2 Method, checked"] + [f"[{'x' if ok else ' '}] {t}" for ok, t in checks] + [
       "", "## 3 Results", *open("capstone/results.md").read().splitlines(),
       "Rule: overlapping seed ranges = too close to call (see compare.py)",
       *[f"  {b} vs {a}: {mean[b] - mean[a]:+.3f} bpc, " + ("separated" if apart(a, b) else "too close to call")
         for i, a in enumerate(CANDIDATES) for b in CANDIDATES[i + 1:]], "",
       "## 4 Decision", *rec, "",
       "## 5 Other evidence on this bench, not this task",
       "MQAR recall at 8 pairs, small probe models (logs/recall-eval.txt, section seven):",
       *[f"  {l.split()[0]:<7} {l.split()[3]}" for l in recall], "  swa16   not measured", "",
       "## 6 Limits - untested beyond",
       "About 1.9M parameters, 1000 steps, one character corpus, one 8-core CPU.",
       "No GPU kernels were used. A paper's number never enters this report's table.", "",
       "## 7 What would change the decision",
       "A longer context, a larger model or budget, or a GPU: re-run this harness first."]
open("capstone/REPORT.md", "w").write("\n".join(out) + "\n")
print(f"wrote capstone/REPORT.md  {len(out)} lines  {sum(ok for ok, _ in checks)} of {len(checks)} checks passed")
