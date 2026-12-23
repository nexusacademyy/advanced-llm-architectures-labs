"""train_tree.py - train a tree network on exprs.py: fixed seed, Adam, a fixed step budget."""
import argparse, collections, time
import torch
import torch.nn.functional as F
import exprs, recursive

SEED, BATCH = 1337, 64


@torch.no_grad()
def accuracy(model, trees):
    """Share of trees whose predicted digit is the true value, overall and by depth."""
    pred = model.forward_batch(recursive.flatten(trees)).argmax(-1).tolist()
    hit, tot = collections.Counter(), collections.Counter()
    for t, p in zip(trees, pred):
        k = exprs.depth(t)
        tot[k] += 1
        hit[k] += p == exprs.value(t)
    return sum(hit.values()) / len(trees), {k: hit[k] / tot[k] for k in sorted(tot)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")                    # a class in recursive.py
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=1)   # tiny ops: one thread is fastest
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(SEED)
    train, val, deep = exprs.splits()
    m = getattr(recursive, a.model)(d=a.d)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(SEED)
    print(f"{a.model}: {sum(p.numel() for p in m.parameters()):,} params   train {len(train):,} "
          f"trees   val {len(val):,}   deep {len(deep):,}   batch {BATCH}   steps {a.steps}")
    t0, run = time.perf_counter(), 0.0
    for step in range(1, a.steps + 1):
        ix = torch.randint(len(train), (BATCH,), generator=g).tolist()
        batch = [train[i] for i in ix]
        loss = F.cross_entropy(m.forward_batch(recursive.flatten(batch)),
                               torch.tensor([exprs.value(t) for t in batch]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        run += loss.item()
        if step % a.every == 0:
            acc, _ = accuracy(m, val)
            print(f"step {step:>5}  loss {run / a.every:.3f}  val acc {acc:.3f}  "
                  f"elapsed {time.perf_counter() - t0:5.1f} s")
            run = 0.0
    for name, trees in (("val", val), ("deep", deep)):
        acc, by = accuracy(m, trees)
        print(f"{name:<5} {acc:.3f}   by depth  " + "  ".join(f"{k}:{v:.2f}" for k, v in by.items()))
    import os; os.makedirs("checkpoints", exist_ok=True)
    torch.save({"model": m.state_dict(), "d": a.d, "steps": a.steps, "seed": SEED},
               f"checkpoints/{a.model}-d{a.d}.pt")
