"""train.py - train an archlab model on the shared split. Fixed seed, AdamW, a fixed budget."""
import argparse, math, os, sys, time
import numpy as np
import torch
import data

B, T, SEED = 32, 256, int(os.environ.get("SEED", "1337"))


def get_batch(ids, gen, b=B, t=T):
    """b random windows of t+1 characters: x is the window, y is x shifted by one."""
    ix = torch.randint(len(ids) - t - 1, (b,), generator=gen).tolist()
    w = torch.from_numpy(np.stack([ids[i:i + t + 1] for i in ix]).astype(np.int64))
    return w[:, :-1], w[:, 1:]


def lr_at(step, steps, peak=3e-3, warm=50):
    """Linear warm-up, then cosine decay to a tenth of the peak."""
    if step < warm:
        return peak * (step + 1) / warm
    p = (step - warm) / max(1, steps - warm)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def quick_val(model, val, n=8):
    """Val loss on the SAME 8 batches every time (their own seed), for the log only."""
    model.eval()
    g = torch.Generator().manual_seed(0)
    loss = sum(model(*get_batch(val, g))[1].item() for _ in range(n)) / n
    model.train()
    return loss


def train(model, steps, every=100, log=print):
    train_ids, _ = data.load("train")
    val_ids, _ = data.load("val")
    gen = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_at(0, steps), weight_decay=0.1)
    t0 = tl = time.perf_counter()
    run = 0.0
    for step in range(1, steps + 1):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step - 1, steps)
        x, y = get_batch(train_ids, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += loss.item()
        if step % every == 0 or step == steps:
            now = time.perf_counter()
            n = every if step % every == 0 else step % every
            log(f"step {step:>5}  train {run / n:.3f}  val {quick_val(model, val_ids):.3f}  "
                f"{(now - tl) / n:.3f} s/step  elapsed {now - t0:6.1f} s")
            if hasattr(model, "load_line"):          # MoE models also log their expert load
                log(model.load_line())
            run, tl = 0.0, time.perf_counter()
    return time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="attn")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--out")
    a = ap.parse_args()
    a.out = a.out or f"checkpoints/{a.arch}.pt"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    logf = open(a.out.replace(".pt", ".log"), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    torch.manual_seed(SEED)
    _, vocab = data.load("train")
    from bench import build                  # the same registry bench.py measures
    model = build(a.arch, vocab)
    log(f"{a.arch}  torch {torch.__version__}  threads {torch.get_num_threads()}  seed {SEED}  "
        f"batch {B} x {T}  steps {a.steps}  params {sum(p.numel() for p in model.parameters()):,}")
    secs = train(model, a.steps, a.every, log)
    torch.save({"model": model.state_dict(), "vocab": vocab, "steps": a.steps, "seed": SEED,
                "batch": [B, T], "corpus_sha256": data.PIN}, a.out)
    log(f"done: {a.steps} steps in {secs:.1f} s, saved {a.out}")
