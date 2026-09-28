"""sample.py - generate text from any archlab checkpoint: temperature, top-k, a fixed seed."""
import argparse, textwrap
import torch
import bench


@torch.no_grad()
def generate(model, vocab, prompt, n, temp=1.0, topk=0, seed=1337):
    """temp 0 = greedy (always the most likely character); top-k keeps only the k best."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.tensor([[vocab.index(c) for c in prompt]])
    model.eval()
    for _ in range(n):
        logits = model(idx[:, -model.ctx:])[0][0, -1]
        if temp == 0:
            nxt = logits.argmax().view(1)
        else:
            logits = logits / temp
            if topk:
                kth = torch.topk(logits, topk).values[-1]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=g)
        idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    return "".join(vocab[i] for i in idx[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=bench.ARCHS)
    ap.add_argument("--ckpt")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--prompt", default="Once upon a time")
    a = ap.parse_args()
    path = a.ckpt or f"checkpoints/{a.arch}.pt"
    vocab = torch.load(path)["vocab"]
    model = bench.checkpoint(a.arch, path, vocab)
    text = generate(model, vocab, a.prompt, a.n, a.temp, a.topk, a.seed)
    print(f"{a.arch}   temp {a.temp}   top-k {a.topk or 'off'}   seed {a.seed}   {a.n} chars")
    print(textwrap.fill(text.replace("\n", " | "), 96))
