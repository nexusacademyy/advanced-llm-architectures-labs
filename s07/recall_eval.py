"""recall_eval.py - every recall checkpoint on 1,024 sequences it has never seen (seed 999),
overall and by where the pair sat in the list: the first quarter of pairs vs the last."""
import os, sys
sys.path.insert(0, os.getcwd())             # archlab's recall.py, not this folder's
import glob, torch
import recall

torch.set_num_threads(4)
print(f"{'model':<8}{'pairs':>6}{'params':>10}{'recall':>9}{'first quarter':>15}{'last quarter':>14}")
for path in sorted(glob.glob("checkpoints/recall-*.pt"), key=lambda p: (p.split("-")[1], int(p.split("-")[2][:-3]))):
    ck = torch.load(path)
    n = ck["pairs"]
    m = recall.build(ck["arch"], n)
    m.load_state_dict(ck["model"])
    m.eval()
    x, y = recall.batch(n, 1024, torch.Generator().manual_seed(999))
    with torch.no_grad():
        pred = m(x)[0].argmax(-1)
    keys = x[:, 0:2 * n:2]                                  # the pairs, in listed order
    q = x[:, 2 * n::2]                                      # the queries
    rank = (q[:, :, None] == keys[:, None, :]).float().argmax(-1)   # which pair each query asks for
    hit = (pred[:, 2 * n::2] == y[:, 2 * n::2]).float()
    first, last = hit[rank < n // 4].mean(), hit[rank >= n - n // 4].mean()
    print(f"{ck['arch']:<8}{n:>6}{sum(p.numel() for p in m.parameters()):>10,}{hit.mean():>9.1%}"
          f"{first:>15.1%}{last:>14.1%}")
