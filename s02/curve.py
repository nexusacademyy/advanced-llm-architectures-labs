"""Plot a train.py log as text: one bar per logged step, train and val loss side by side."""
import re, sys
path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/attn.log"
rows = [tuple(map(float, m.groups())) for m in
        (re.search(r"step +(\d+) +train ([\d.]+) +val ([\d.]+)", l) for l in open(path)) if m]
top = max(r[1] for r in rows)
print(f"{'step':>5}  {'train':>6}  {'val':>6}   0 {'-' * 50} {top:.1f} nats")
for step, tr, va in rows:
    print(f"{int(step):>5}  {tr:6.3f}  {va:6.3f}   |{'#' * round(50 * va / top)}")
