"""kv_config.py - the KV cache size, from config.json alone."""
import json
from kv_common import config_path, REPO

c = json.load(open(config_path()))
card = open(config_path().replace("config.json", "README.md")).read()
lic = [l.split(":")[1].strip() for l in card.splitlines() if l.startswith("license:")][0]
print(REPO, "  licence on its model card:", lic)
print("config.json")
for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hidden_size",
          "max_position_embeddings", "torch_dtype"):
    print(f"   {k:26s} {c.get(k)}")
L, H, KV = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
hd = c["hidden_size"] // H
print(f"   head_dim = hidden_size / heads = {c['hidden_size']} / {H} = {hd}")
print()
print("bytes per token = 2 (K and V) x layers x kv_heads x head_dim x bytes per number")
for name, b in (("fp32 (this bench)", 4), ("bf16 (its config)", 2)):
    print(f"   {name:18s} 2 x {L} x {KV} x {hd} x {b} = {2 * L * KV * hd * b:,d} bytes")
