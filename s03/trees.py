"""Look at the tree data before any model sees it."""
import os, sys
sys.path.insert(0, os.getcwd())
import collections
import exprs

train, val, deep = exprs.splits()
for t in train[:4]:
    print(f"{exprs.show(t):<34} depth {exprs.depth(t)}  nodes {exprs.size(t):>2}  value {exprs.value(t)}")
print()
for name, ts in (("train", train), ("val", val), ("deep", deep)):
    c = collections.Counter(exprs.depth(t) for t in ts)
    print(f"{name:<6}{len(ts):>7,} trees   by depth  " + "  ".join(f"{k}:{c[k]:,}" for k in sorted(c)))
v = collections.Counter(exprs.value(t) for t in train)
print(f"\nanswers in train: most common {v.most_common(1)[0][0]} ({v.most_common(1)[0][1] / len(train):.3f})"
      f", least common {min(v, key=v.get)} ({min(v.values()) / len(train):.3f})   chance = 0.100")
print(f"largest deep tree: {max(exprs.size(t) for t in deep)} nodes")
