"""cm_crop.py - reuse a prompt's cache: copy it, continue, crop back, continue differently."""
from kv_common import load, val_ids
import copy, time, torch

tok, model = load()
ids = val_ids(tok, 512)
prefix, a, b = ids[:, :480], ids[:, 480:496], ids[:, 496:512]
with torch.no_grad():
    t0 = time.perf_counter()
    kv = model(prefix, use_cache=True).past_key_values
    t_prefix = time.perf_counter() - t0
    print(f"prefix 480 tokens cached in {t_prefix:.2f} s   seq {kv.get_seq_length()}")
    work = copy.deepcopy(kv)
    model(a, past_key_values=work, use_cache=True)
    print(f"   + continuation A, 16 tokens   seq {work.get_seq_length()}")
    work.crop(-16)
    print(f"   crop(-16)                     seq {work.get_seq_length()}")
    t0 = time.perf_counter()
    lb = model(b, past_key_values=work, use_cache=True).logits
    t_reuse = time.perf_counter() - t0
    print(f"   + continuation B, 16 tokens   seq {work.get_seq_length()}   {t_reuse:.2f} s")
    t0 = time.perf_counter()
    full = model(torch.cat([prefix, b], 1), use_cache=False).logits[:, -16:]
    t_full = time.perf_counter() - t0
    print(f"from scratch, prefix + B, 496 tokens          {t_full:.2f} s")
    print(f"   largest logit difference {(lb - full).abs().max().item():.1e}"
          f"   same next tokens: {bool((lb.argmax(-1) == full.argmax(-1)).all())}")
    print(f"   the untouched copy still holds seq {kv.get_seq_length()}")
