"""kv_inspect.py - one forward pass, then measure the cache it left behind."""
import json, torch
from kv_common import load, val_ids, cache_bytes, config_path

tok, model = load()
c = json.load(open(config_path()))
per_tok = 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * (c["hidden_size"] // c["num_attention_heads"]) * 4
for n in (256, 1024):
    ids = val_ids(tok, n)
    with torch.no_grad():
        out = model(ids, use_cache=True)
    kv = out.past_key_values
    l0 = kv.layers[0]
    print(f"prompt {ids.shape[1]:5d} tokens -> {type(kv).__name__}, {len(kv.layers)} layers of {type(l0).__name__}")
    print(f"   layer 0 keys {tuple(l0.keys.shape)} values {tuple(l0.values.shape)} {l0.keys.dtype}")
    print(f"   measured  {cache_bytes(kv):12,d} bytes   (sum of every tensor's nbytes)")
    print(f"   formula   {per_tok * n:12,d} bytes   ({per_tok:,d} x {n})")
