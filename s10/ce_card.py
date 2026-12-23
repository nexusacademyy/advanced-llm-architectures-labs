"""ce_card.py - the re-ranker's licence, size and input limit, read from the local files."""
import glob, json, os, re
os.environ["HF_HUB_OFFLINE"] = "1"
d = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L6-v2/snapshots/*"))[0]
card = open(f"{d}/README.md").read()
cfg = json.load(open(f"{d}/config.json"))
tok = json.load(open(f"{d}/tokenizer_config.json"))
print("cross-encoder/ms-marco-MiniLM-L6-v2")
print("licence:", re.search(r"^license: (.+)$", card, re.M).group(1))
print(f"layers {cfg['num_hidden_layers']}   hidden {cfg['hidden_size']}   labels {cfg.get('num_labels', len(cfg.get('id2label', {1: 0})))}"
      f"   max tokens {tok['model_max_length']}")
row = next(l for l in card.splitlines() if l.startswith("| cross-encoder/ms-marco-MiniLM-L6-v2"))
print("card row:", " ".join(row.split()))
print("card:", next(l for l in card.splitlines() if "Runtime was computed" in l).strip())
