"""meta.py - the pair on this bench: repo, licence tag (Hub API, live), tokenizer. No weights loaded."""
import json, urllib.request

PAIR = ("EleutherAI/pythia-160m", "state-spaces/mamba-130m-hf", "state-spaces/mamba-130m")


def card(repo):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=20) as r:
        d = json.load(r)
    return (d.get("cardData") or {}).get("license") or "none declared", d.get("createdAt", "")[:10]


print(f"  {'repo':28s} {'licence tag':14s} on the Hub since")
for repo in PAIR:
    lic, made = card(repo)
    note = "   the original, before the -hf conversion" if repo.endswith("130m") else ""
    print(f"  {repo:28s} {lic:14s} {made}{note}")
print("  both: the Pile, about 300 billion tokens, GPT-NeoX tokenizer (model cards, Mamba README)")
