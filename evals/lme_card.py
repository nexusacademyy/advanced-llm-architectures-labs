"""lme_card.py - the task's dataset on the Hub: licence tag (live), and its test split size. No download."""
import json, urllib.request

REPO = "EleutherAI/lambada_openai"
with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}", timeout=20) as r:
    d = json.load(r)
lic = (d.get("cardData") or {}).get("license") or "none declared"
with urllib.request.urlopen(f"https://datasets-server.huggingface.co/size?dataset={REPO}", timeout=20) as r:
    s = json.load(r)
rows = {c["config"] + "/" + c["split"]: c["num_rows"] for c in s["size"]["splits"]}
print(f"  {REPO}   licence tag: {lic}")
print(f"  default/test rows: {rows.get('default/test')}   (the harness scores every one unless --limit)")
