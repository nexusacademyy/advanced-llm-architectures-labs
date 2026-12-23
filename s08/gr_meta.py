"""gr_meta.py - what Granite 3.1 1B-A400M is, read from its own files: config.json, the licence tag and
the parameter count from the safetensors header. Nothing is loaded into memory here."""
import json, struct, urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download
from gr_common import REPO

snap = Path(snapshot_download(REPO, local_files_only=True))
cfg = json.loads((snap / "config.json").read_text())
with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}", timeout=20) as r:
    lic = (json.load(r).get("cardData") or {}).get("license") or "none declared"
print(f"{REPO}   licence tag: {lic}")
print(f"config.json  {cfg['architectures'][0]}   stored as {cfg['torch_dtype']}")
for k in ("num_hidden_layers", "hidden_size", "num_local_experts", "num_experts_per_tok",
          "intermediate_size", "router_aux_loss_coef"):
    print(f"   {k:22s} {cfg[k]}")
raw = (snap / "model.safetensors").read_bytes()[:8]
head = json.loads((snap / "model.safetensors").open("rb").read(8 + struct.unpack("<Q", raw)[0])[8:])
count = lambda t: eval("*".join(map(str, t["shape"])) or "1")
total = sum(count(t) for k, t in head.items() if k != "__metadata__")
expert = sum(count(t) for k, t in head.items() if "_linear." in k)          # input_linear, output_linear
k, n = cfg["num_experts_per_tok"], cfg["num_local_experts"]
active = total - expert + expert * k // n
print(f"parameters   total {total:,}   in experts {expert:,} ({100 * expert / total:.0f} %)")
print(f"one token    {k} of {n} experts per layer -> active {active:,} ({100 * active / total:.0f} % of total)")
print(f"fp32 weights {4 * total / 2**30:.2f} GiB to hold, whichever experts a token uses")
