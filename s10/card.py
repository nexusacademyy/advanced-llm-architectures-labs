"""card.py - two small embedding models: licence from the card, size from the weights."""
import glob, os, re
os.environ["HF_HUB_OFFLINE"] = "1"
import sys; sys.path.insert(0, "rag")
from embed import MODELS, load

print(f"{'model':<40}{'licence':>12}{'params':>13}{'dim':>6}{'max tokens':>12}")
for key, mid in MODELS.items():
    card = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{mid.replace('/', '--')}/snapshots/*/README.md"))[0]
    lic = re.search(r"^license: (\S+)", open(card).read(), re.M).group(1)
    m = load(key)
    p = sum(x.numel() for x in m.parameters())
    print(f"{mid:<40}{lic:>12}{p:>13,}{m.get_embedding_dimension():>6}{m.max_seq_length:>12}")
print("\nlicence = the 'license:' line in each model card's front matter (README.md, local cache)")
