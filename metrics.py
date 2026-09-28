"""metrics.py - the one quality number of every row, computed the same way for every model.
Mean cross-entropy, in nats per character, over a FIXED slice of val: its first 262,144
characters, cut into windows of 256. Perplexity and bits per character are this one number."""
import math
import torch
import torch.nn.functional as F
import data

EVAL_CHARS, CTX = 1 << 18, 256
LN2 = math.log(2)


@torch.no_grad()
def val_nats(model, n_chars=EVAL_CHARS, t=CTX, stride=None, split="val", batch=64):
    """Windows start every `stride` characters. The first window scores all t positions;
    every later one scores only its last `stride`, so each character is scored exactly once."""
    stride = stride or t
    ids = torch.from_numpy(data.load(split)[0][:n_chars + 1].astype("int64"))
    starts = list(range(0, n_chars - t + 1, stride))
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(starts), batch):
        s = starts[i:i + batch]
        x = torch.stack([ids[j:j + t] for j in s])
        y = torch.stack([ids[j + 1:j + t + 1] for j in s])
        logits = model(x)[0]
        nll = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(len(s), t)
        for j, row in zip(s, nll):
            row = row if j == 0 else row[t - stride:]
            total, count = total + row.sum().item(), count + row.numel()
    return total / count


def report(nats):
    """One number, three names: loss in nats, perplexity = e^loss, bits/char = loss / ln 2."""
    return {"loss": nats, "ppl": math.exp(nats), "bpc": nats / LN2}
