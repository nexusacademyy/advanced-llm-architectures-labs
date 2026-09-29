"""bench.py - ONE harness for every row of results.md: speed, memory and quality.
Speed:   training steps of a fresh model, warm-up excluded, 3 repeats, median and spread.
Memory:  peak resident set size of this process.
Quality: val bits per character (metrics.py) of the checkpoint train.py wrote - refused
         unless it was trained on the shared corpus for the shared budget."""
import argparse, importlib, resource, statistics, time
import torch
import data, metrics
from train import get_batch, B, T, SEED

ARCHS = {"attn": "attn.TinyLM",      # every later section adds one line here
         "looped": "looped.LoopedLM",
         "swa16": "swa.SWA16",
         "swa64": "swa.SWA64",
         "linear": "linear_attn.LinearLM",
         "ssm": "ssm.MambaLM",
         "hybrid": "hybrid.HybridLM",
         "moe": "moe.MoELM",
         "moe_noaux": "moe.MoENoAux",
         "moe_tilt": "moe.MoETilt",
         "moe_tilt_aux": "moe.MoETiltAux"}
BUDGET = 1000                        # training steps every compared row must have had


def build(arch, vocab):
    mod, cls = ARCHS[arch].rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls)(len(vocab))


def checkpoint(arch, path, vocab):
    ck = torch.load(path)
    if ck["steps"] != BUDGET or ck["corpus_sha256"] != data.PIN:
        raise SystemExit(f"REFUSED {path}: {ck['steps']} steps on {ck['corpus_sha256'][:12]}, "
                         f"bench needs {BUDGET} steps on {data.PIN[:12]}")
    m = build(arch, vocab)
    m.load_state_dict(ck["model"])
    return m


def speed(arch, vocab, ids, warmup, steps, repeats):
    """Seconds per training step: warm-up steps timed but excluded, then median per repeat."""
    torch.manual_seed(SEED)
    m = build(arch, vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(SEED)

    def one():
        t = time.perf_counter()
        _, loss = m(*get_batch(ids, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return time.perf_counter() - t
    warm = [one() for _ in range(warmup)]
    return warm, [statistics.median(one() for _ in range(steps)) for _ in range(repeats)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=ARCHS)
    ap.add_argument("--ckpt")
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ids, vocab = data.load("train")
    model = checkpoint(a.arch, a.ckpt or f"checkpoints/{a.arch}.pt", vocab)   # refuse first
    params = sum(p.numel() for p in model.parameters())
    print(f"{a.arch}: {params:,} params   torch {torch.__version__}   threads {a.threads}   "
          f"seed {SEED}   batch {B} x {T}")
    warm, reps = speed(a.arch, vocab, ids, a.warmup, a.steps, a.repeats)
    print("warm-up (excluded) " + "  ".join(f"{w:.3f}" for w in warm) + "   s/step")
    for i, r in enumerate(reps, 1):
        print(f"repeat {i}: median of {a.steps} steps  {r:.3f} s/step")
    s = statistics.median(reps)
    print(f"speed    {s:.3f} s/step  (spread {min(reps):.3f}-{max(reps):.3f})   "
          f"{B * T / s:,.0f} tok/s")
    q = metrics.report(metrics.val_nats(model))
    print(f"quality  val loss {q['loss']:.4f} nats   ppl {q['ppl']:.3f}   {q['bpc']:.4f} bits/char")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"memory   peak RSS {rss:,.0f} MiB")
    print(f"| {a.arch} | {params / 1e6:.2f}M | {s:.3f} ({min(reps):.3f}-{max(reps):.3f}) | "
          f"{B * T / s:,.0f} | {rss:,.0f} MiB | {q['bpc']:.3f} | {a.threads} threads, "
          f"{BUDGET} steps{model.note() if hasattr(model, 'note') else ''} |")
