"""Both 1000-step logs side by side: val loss every 100 steps."""
import re

rows = {}
for arch in ("attn", "looped"):
    for line in open(f"checkpoints/{arch}.log"):
        m = re.match(r"step +(\d+) .* val ([\d.]+) .* elapsed +([\d.]+) s", line)
        if m:
            rows.setdefault(int(m[1]), {})[arch] = (float(m[2]), float(m[3]))
print(f"{'step':>6}{'attn val':>10}{'looped val':>12}{'difference':>12}")
for s in sorted(rows):
    (va, _), (vl, _) = rows[s]["attn"], rows[s]["looped"]
    print(f"{s:>6}{va:>10.3f}{vl:>12.3f}{vl - va:>+12.3f}")
print("\nsame data, seed, batch and 1000-step schedule; val = the same 8 batches every time")
print("speed is NOT read from these logs: bench.py measures it, on a quiet machine")
