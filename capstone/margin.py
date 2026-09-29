"""capstone/margin.py - how far each verdict is from flipping: the clear gap between two seed ranges,
against the widest seed range of the pair. Reads quality.txt only."""
Q = {}
for line in open("capstone/quality.txt").read().splitlines()[1:]:
    f = line.split()
    Q[f[0]] = tuple(map(float, f[5].split("-")))
names = list(Q)
print(f"{'pair':<17} {'clear gap':>9}   {'widest seed range':>17}   gap / range")
for i, a in enumerate(names):
    for b in names[i + 1:]:
        (la, ha), (lb, hb) = Q[a], Q[b]
        gap = max(lb - ha, la - hb)
        wide = max(ha - la, hb - lb)
        print(f"{b + ' vs ' + a:<17} {gap:9.3f}   {wide:17.3f}   {gap / wide:11.1f}")
