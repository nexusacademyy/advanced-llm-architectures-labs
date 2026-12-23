"""cm_static.py - a static cache takes its whole size up front."""
from kv_common import load, val_ids, cache_bytes
import time, torch
from transformers import StaticCache

tok, model = load()
ids = val_ids(tok, 64)
kv = StaticCache(config=model.config, max_cache_len=512)
with torch.no_grad():
    model(ids[:, :1], past_key_values=kv, use_cache=True)    # layers allocate on first use
    kv.reset()
    print(f"{type(kv).__name__}(max_cache_len=512): {len(kv.layers)} x {type(kv.layers[0]).__name__}")
    print(f"   allocated, empty           seq {kv.get_seq_length():4d}  {cache_bytes(kv):11,d} bytes")
    model(ids, past_key_values=kv, use_cache=True)
    print(f"   after the 64-token prompt  seq {kv.get_seq_length():4d}  {cache_bytes(kv):11,d} bytes")
    print(f"   = 46,080 x 512 = {46080 * 512:,d}: sized for 512 tokens, whatever is used")
    out = {}
    for impl in ("dynamic", "static"):
        t0 = time.perf_counter()
        g = model.generate(ids, max_new_tokens=32, do_sample=False, cache_implementation=impl,
                           pad_token_id=tok.eos_token_id)
        out[impl] = g[0, 64:].tolist()
        print(f"   generate 32, cache_implementation={impl:7s} {time.perf_counter() - t0:5.2f} s")
print("   same 32 tokens:", out["dynamic"] == out["static"])
