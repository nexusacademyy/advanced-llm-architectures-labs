"""probes.py TASK ARCH - three synthetic probes, one tiny model each, trained from scratch.
  selcopy    8 content tokens scattered among noise; at 8 markers, write them back in order
  induction  32 random tokens, then the same 32 again: every token of the copy can be looked up
  mqar       8 key-value pairs, then every key again: answer its value (recall.py, lecture 64)
Two layers, width 64, seed 0, batch 64, one thread. Accuracy on 1,024 sequences never trained on."""
import argparse, os, sys, time
sys.path.insert(0, os.getcwd())                 # archlab: attn.py, ssm.py, recall.py
import torch
import torch.nn.functional as F
import recall

NOISE, MARK = 16, 17                            # selcopy: tokens 0-15 are content


def selcopy(b, g, n=8, t=48):
    pos = torch.rand(b, t, generator=g).argsort(1)[:, :n].sort(1).values
    content = torch.randint(16, (b, n), generator=g)
    x = torch.full((b, t), NOISE).scatter(1, pos, content)
    x = torch.cat([x, torch.full((b, n), MARK)], 1)
    y = torch.full_like(x, -100)
    y[:, t:] = content                          # at marker i, the i-th content token
    return x, y


def induction(b, g, n=32):
    first = torch.randint(16, (b, n), generator=g)
    x = torch.cat([first, first], 1)
    y = torch.full_like(x, -100)
    y[:, n:-1] = first[:, 1:]                   # inside the copy, the next token was seen before
    return x, y


TASKS = {"selcopy": (selcopy, 18, 56), "induction": (induction, 16, 64),
         "mqar": (lambda b, g: recall.batch(8, b, g), recall.K + recall.V, 32)}


def build(arch, vocab, ctx):
    if arch == "attn":
        from attn import TinyLM
        return TinyLM(vocab, d=64, n_layer=2, n_head=4, ctx=ctx)
    from ssm import MambaLM
    return MambaLM(vocab, d=80 if arch == "ssm80" else 64, n_layer=2)   # ssm80: wider, to bracket attn


def acc_of(model, x, y):
    logits, _ = model(x)
    m = y != -100
    return F.cross_entropy(logits[m], y[m]), (logits.argmax(-1)[m] == y[m]).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("arch", choices=["attn", "ssm", "ssm80"])
    ap.add_argument("--steps", type=int, default=600)
    a = ap.parse_args()
    torch.set_num_threads(1)
    make, vocab, ctx = TASKS[a.task]
    torch.manual_seed(0)
    model = build(a.arch, vocab, ctx)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    t0 = time.perf_counter()
    for step in range(1, a.steps + 1):
        loss, acc = acc_of(model, *make(64, g))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = acc_of(model, *make(1024, torch.Generator().manual_seed(999)))[1]
    n = sum(p.numel() for p in model.parameters())
    print(f"{a.task:<10} {a.arch:<5} {n:>9,} params  {a.steps} steps  {time.perf_counter() - t0:>4.0f} s  "
          f"test accuracy {acc:6.1%}", flush=True)


if __name__ == "__main__":
    main()
