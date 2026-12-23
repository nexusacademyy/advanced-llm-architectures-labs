"""cm_dynamic.py - the default cache grows one token at a time."""
from kv_common import load, val_ids, cache_bytes
import torch
from transformers import DynamicCache

tok, model = load()
ids = val_ids(tok, 64)
kv = DynamicCache(config=model.config)
with torch.no_grad():
    r = model(ids, past_key_values=kv, use_cache=True)
    print(f"{type(kv).__name__}: {len(kv.layers)} x {type(kv.layers[0]).__name__}")
    print(f"   after the 64-token prompt  seq {kv.get_seq_length():4d}  {cache_bytes(kv):11,d} bytes")
    nxt = r.logits[:, -1:].argmax(-1)
    for step in range(1, 33):
        r = model(nxt, past_key_values=kv, use_cache=True)
        nxt = r.logits[:, -1:].argmax(-1)
        if step in (1, 16, 32):
            print(f"   after {step:2d} new tokens        seq {kv.get_seq_length():4d}  {cache_bytes(kv):11,d} bytes")
print("   each token adds", f"{cache_bytes(kv) // kv.get_seq_length():,d}", "bytes: the formula's number")
