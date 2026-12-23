"""capstone/compare.py - one table from two sources: quality.txt (3 seeds) and bench.py logs.
Per pair: quality separated only if seed ranges do not overlap; speed a tie if s/step spreads overlap."""
import re

Q = {}
for line in open("capstone/quality.txt").read().splitlines()[1:]:
    f = line.split()
    lo, hi = map(float, f[5].split("-"))
    Q[f[0]] = (float(f[4]), lo, hi)
S = {}
for a in Q:
    log = open(f"capstone/logs/bench-{a}.txt").read()
    s = re.search(r"speed +([\d.]+) s/step +\(spread ([\d.]+-[\d.]+)\) +([\d,]+) tok/s", log)
    rss = re.search(r"peak RSS ([\d,]+) MiB", log).group(1)
    thr = re.search(r"threads (\d+)", log).group(1)
    S[a] = (s.group(1), s.group(2), s.group(3), rss, thr)

rows = ["| architecture | val bpc, 3 seeds | s/step | tok/s | RSS | threads |", "|---|---|---|---|---|---|"]
for a, (m, lo, hi) in Q.items():
    sp, spr, tok, rss, thr = S[a]
    rows.append(f"| {a} | {m:.3f} ({lo:.3f}-{hi:.3f}) | {sp} ({spr}) | {tok} | {rss} MiB | {thr} |")
open("capstone/results.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
print()
names = list(Q)
lohi = {a: tuple(map(float, S[a][1].split("-"))) for a in S}
print(f"{'pair':<17} {'bpc gap':>7}   {'quality':<18} s/step")
for i, a in enumerate(names):
    for b in names[i + 1:]:
        (ma, la, ha), (mb, lb, hb) = Q[a], Q[b]
        q = "separated" if ha < lb or hb < la else "too close to call"
        s = ("tie" if not (lohi[a][1] < lohi[b][0] or lohi[b][1] < lohi[a][0])
             else "faster" if lohi[b][1] < lohi[a][0] else "slower")
        print(f"{b + ' vs ' + a:<17} {mb - ma:+7.3f}   {q:<18} {s}")
