"""kv_gen.py - greedy generation with and without the KV cache: the same tokens, not the same work."""
from kv_common import load, val_ids
import time, torch, transformers

tok, model = load()
print(f"torch {torch.__version__}   transformers {transformers.__version__}   threads {torch.get_num_threads()}")
prompt, N, MARKS = val_ids(tok, 256), 64, (1, 16, 32, 64)


@torch.no_grad()
def generate(use_cache):
    ids, kv, out, ms = prompt, None, [], {}
    for step in range(1, N + 1):
        t0 = time.perf_counter()
        if use_cache:                                   # feed only the new token, keep the cache
            r = model(ids if kv is None else ids[:, -1:], past_key_values=kv, use_cache=True)
            kv = r.past_key_values
        else:                                           # feed the whole sequence, every step
            r = model(ids, use_cache=False)
        nxt = r.logits[:, -1].argmax(-1, keepdim=True)
        ms[step] = 1000 * (time.perf_counter() - t0)
        ids = torch.cat([ids, nxt], 1)
        out.append(nxt.item())
    return out, ms


generate(True)                                          # warm-up, excluded
res = {u: generate(u) for u in (False, True)}
print(f"prompt 256 tokens, {N} new tokens, greedy")
print(f"   {'step':>6s} {'seq length':>11s} {'no cache ms':>12s} {'cache ms':>9s}")
for s in MARKS:
    print(f"   {s:6d} {256 + s - 1:11d} {res[False][1][s]:12.1f} {res[True][1][s]:9.1f}")
for u in (False, True):
    tot = sum(res[u][1].values()) / 1000
    print(f"   {'with' if u else 'without':7s} cache  {tot:6.2f} s  {N / tot:6.1f} tok/s")
print("   same 64 tokens:", res[False][0] == res[True][0])
