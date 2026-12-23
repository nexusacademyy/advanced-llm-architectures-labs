"""recall.py - multi-query associative recall (MQAR, Arora et al. 2023, arXiv 2312.04927).
A sequence lists key-value pairs, then asks for keys again; the answer is the value that
followed that key earlier. No language, no corpus: only the ability to look something up."""
import argparse, time
import torch
import torch.nn.functional as F

K = V = 64                                  # 64 key tokens, 64 value tokens: vocabulary 128


def batch(n_pairs, b, gen):
    """x: n pairs (k v), then every key again in a new order, each followed by its value.
    y: -100 everywhere except where the model has just read a query key."""
    keys = torch.argsort(torch.rand(b, K, generator=gen), dim=1)[:, :n_pairs]
    vals = K + torch.randint(V, (b, n_pairs), generator=gen)
    order = torch.argsort(torch.rand(b, n_pairs, generator=gen), dim=1)
    qk, qv = keys.gather(1, order), vals.gather(1, order)
    pairs = torch.stack([keys, vals], 2).flatten(1)          # k v k v ...
    x = torch.cat([pairs, torch.stack([qk, qv], 2).flatten(1)], 1)
    y = torch.full_like(x, -100)
    y[:, 2 * n_pairs::2] = qv                # at a query key, predict its value
    return x, y


def build(arch, n_pairs):
    """Two layers, width 64: small enough to train in seconds."""
    if arch == "attn":
        from attn import TinyLM
        return TinyLM(K + V, d=64, n_layer=2, n_head=4, ctx=4 * n_pairs)
    if arch == "ssm":
        from ssm import MambaLM
        return MambaLM(K + V, d=64, n_layer=2)
    from hybrid import HybridLM
    return HybridLM(K + V, d=64, layout="sa", n_head=4)


def loss_acc(model, x, y):
    logits, _ = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
    m = y != -100
    return loss, (logits.argmax(-1)[m] == y[m]).float().mean().item()


def run(arch, n_pairs, steps, b=64, seed=0, log=print):
    torch.manual_seed(seed)
    model = build(arch, n_pairs)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        loss, acc = loss_acc(model, *batch(n_pairs, b, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and step % (steps // 4) == 0:
            log(f"  step {step:>4}  loss {loss.item():.3f}  train acc {acc:6.1%}")
    with torch.no_grad():                   # 1,024 fresh sequences it has never seen
        acc = loss_acc(model, *batch(n_pairs, 1024, torch.Generator().manual_seed(999)))[1]
    return model, acc, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["attn", "ssm", "hybrid"])
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--save")
    a = ap.parse_args()
    torch.set_num_threads(1)                # one core per run: the sweep runs them side by side
    print(f"{a.arch}  {a.pairs} pairs  seed 0  batch 64  lr 3e-3  one thread", flush=True)
    model, acc, secs = run(a.arch, a.pairs, a.steps, log=lambda s: print(s, flush=True))
    n = sum(p.numel() for p in model.parameters())
    print(f"{a.arch}: {n:,} params  {a.pairs} pairs  {a.steps} steps  {secs:.0f} s  "
          f"test recall {acc:.1%}  (chance {1 / V:.1%})")
    if a.save:
        torch.save({"model": model.state_dict(), "arch": a.arch, "pairs": a.pairs,
                    "steps": a.steps}, a.save)
