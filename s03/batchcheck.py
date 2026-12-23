"""Step by step versus one level at a time: same numbers? and how long does each take?"""
import os, sys, time
sys.path.insert(0, os.getcwd())
import torch
import exprs, recursive

torch.set_num_threads(1)
torch.manual_seed(0)
m = recursive.RvNN()
_, val, _ = exprs.splits()
trees = val[:512]
with torch.no_grad():
    t0 = time.perf_counter()
    a = torch.stack([m.out(m.encode(t)) for t in trees])
    t1 = time.perf_counter()
    f = recursive.flatten(trees)
    b = m.forward_batch(f)
    t2 = time.perf_counter()
print(f"512 trees, {len(f['tok']):,} nodes, {f['max_h']} levels above the leaves   torch threads 1")
print(f"step by step (encode)      {t1 - t0:6.3f} s")
print(f"level by level (batched)   {t2 - t1:6.3f} s")
print(f"max |difference| in logits {(a - b).abs().max():.2e}   allclose(atol=1e-6): {torch.allclose(a, b, atol=1e-6)}")
