"""cm_quant.py - QuantizedCache needs a backend; without one, quantize the real cache by hand."""
from kv_common import load, val_ids, cache_bytes
import importlib.util, copy, torch

for m in ("optimum.quanto", "hqq"):
    try:
        found = importlib.util.find_spec(m) is not None
    except ModuleNotFoundError:
        found = False
    print(f"backend {m:15s} installed: {found}")
tok, model = load()
ids = val_ids(tok, 512)


def q(x, bits, dim):
    """symmetric integer quantization with one scale per slice along dim, then back to float"""
    top = 2 ** (bits - 1) - 1
    s = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / top
    return (x / s).round().clamp(-top, top) * s, s.numel()


@torch.no_grad()
def greedy(kv, first, n=32):
    out, nxt = [], first
    for _ in range(n):
        nxt = model(nxt, past_key_values=kv, use_cache=True).logits[:, -1:].argmax(-1)
        out.append(nxt.item())
    return out


with torch.no_grad():
    r = model(ids, use_cache=True)
kv, first = r.past_key_values, r.logits[:, -1:].argmax(-1)
ref = greedy(copy.deepcopy(kv), first)
full = cache_bytes(kv)
print(f"fp32 cache of 512 tokens {full:,d} bytes")
print(f"   {'bits':>4s} {'bytes':>11s} {'of fp32':>8s} {'mean rel err':>13s} {'tokens before the first change':>31s}")
for bits in (8, 4, 2):
    kq, nbytes, err = copy.deepcopy(kv), 0, []
    for l in kq.layers:
        k, sk = q(l.keys, bits, dim=-2)        # keys: one scale per channel (KIVI)
        v, sv = q(l.values, bits, dim=-1)      # values: one scale per token
        err += [((k - l.keys).norm() / l.keys.norm()).item(), ((v - l.values).norm() / l.values.norm()).item()]
        nbytes += (l.keys.numel() + l.values.numel()) * bits // 8 + 4 * (sk + sv)
        l.keys, l.values = k, v
    g = greedy(kq, first)
    same = next((i for i, (x, y) in enumerate(zip(g, ref)) if x != y), 32)
    print(f"   {bits:4d} {nbytes:11,d} {100 * nbytes / full:7.1f}% {sum(err) / len(err):13.3f} {same:26d} of 32")
