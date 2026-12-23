"""sinks.py - a fixed-size KV cache: the most recent tokens, with or without the first few."""
import torch


def evict(cache, sinks, window):
    """keep, per row, the first sinks[b] tokens and the most recent ones, window tokens in all"""
    L = cache.layers[0].keys.shape[2]
    if L <= window:
        return
    first, recent = torch.arange, lambda n: torch.arange(L - n, L)
    keep = torch.stack([torch.cat([first(s), recent(window - s)]) for s in sinks])
    for layer in cache.layers:
        i = keep[:, None, :, None].expand(-1, layer.keys.shape[1], -1, layer.keys.shape[3])
        layer.keys, layer.values = layer.keys.gather(2, i), layer.values.gather(2, i)


@torch.no_grad()
def stream_nll(model, ids, sinks, window):
    """read ids one token at a time, one row per sink setting; positions stay the real ones"""
    rows, kv, nll = len(sinks), None, []
    for t in range(ids.shape[1] - 1):
        r = model(ids[:, t:t + 1].expand(rows, 1), past_key_values=kv, use_cache=True,
                  position_ids=torch.full((rows, 1), t))
        kv = r.past_key_values
        nll.append(-torch.log_softmax(r.logits[:, -1], -1)[:, ids[0, t + 1]])
        evict(kv, sinks, window)
    return torch.stack(nll, 1), kv


@torch.no_grad()
def dense_nll(model, ids):
    """the reference: every token sees every earlier token, in one forward pass"""
    lp = torch.log_softmax(model(ids).logits[0, :-1], -1)
    return -lp.gather(1, ids[0, 1:, None])[:, 0]
