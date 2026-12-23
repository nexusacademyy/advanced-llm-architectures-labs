"""kv_sizes.py - the formula at real lengths, for two models of about the same size."""
import json
from kv_common import config_path

rows = []
for repo in ("HuggingFaceTB/SmolLM2-135M", "EleutherAI/pythia-160m"):
    c = json.load(open(config_path(repo)))
    H = c["num_attention_heads"]
    rows.append((repo.split("/")[1], c["num_hidden_layers"], H, c.get("num_key_value_heads", H), c["hidden_size"] // H))
L, H, KV, hd = rows[0][1:]
rows.append(("SmolLM2, no GQA", L, H, H, hd))
print(f"fp32, batch 1 unless marked        {'layers':>6s} {'heads':>5s} {'kv':>3s} {'hd':>3s} {'per token':>10s} {'2,048':>9s} {'8,192':>9s} {'8,192 x8':>9s}")
for name, L, H, KV, hd in rows:
    b = 2 * L * KV * hd * 4
    mib = lambda n: f"{b * n / 2**20:,.0f} MiB"
    print(f"   {name:31s} {L:6d} {H:5d} {KV:3d} {hd:3d} {b:10,d} {mib(2048):>9s} {mib(8192):>9s} {mib(8192 * 8):>9s}")
