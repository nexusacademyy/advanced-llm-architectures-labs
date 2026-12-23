"""pt_tok.py - is it really the same tokenizer? Encode the same validation text with both."""
from pt_common import MODELS, val_text
from transformers import AutoTokenizer

text = val_text(200_000)
ids = {k: AutoTokenizer.from_pretrained(r)(text)["input_ids"] for k, r in MODELS.items()}
print(f"validation text: {len(text):,} characters of held-out TinyStories")
for k, v in ids.items():
    print(f"{k:7s} {len(v):>7,} tokens   first ten: {v[:10]}")
print("identical token ids:", ids["mamba"] == ids["pythia"],
      f"   {len(text) / len(ids['mamba']):.2f} characters per token")
