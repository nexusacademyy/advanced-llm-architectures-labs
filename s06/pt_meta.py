"""pt_meta.py - what the two checkpoints are: class, parameters, licence tag, tokenizer."""
from pt_common import MODELS, load
import json, urllib.request
import torch, transformers

print(f"torch {torch.__version__}   transformers {transformers.__version__}   threads {torch.get_num_threads()}")


def licence(repo):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=20) as r:
        return (json.load(r).get("cardData") or {}).get("license") or "none declared"


for name, repo in MODELS.items():
    tok, model, _ = load(name)
    n = sum(p.numel() for p in model.parameters())
    lic = licence(repo)
    print(f"{repo:28s} {type(model).__name__:22s} {n:>12,} params   licence tag: {lic}")
    print(f"{'':28s} tokenizer {type(tok).__name__}, vocab {len(tok):,}, "
          f"layers {model.config.num_hidden_layers}, width {model.config.hidden_size}")
    del model
print(f"{'state-spaces/mamba-130m':28s} the original, before the -hf conversion      licence tag: "
      f"{licence('state-spaces/mamba-130m')}")
