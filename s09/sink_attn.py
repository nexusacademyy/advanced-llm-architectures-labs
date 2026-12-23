"""sink_attn.py - where does attention go? The share every query gives the very first token."""
from kv_common import REPO, val_ids
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32, attn_implementation="eager").eval()
ids = val_ids(tok, 512)
with torch.no_grad():
    att = model(ids, output_attentions=True).attentions      # 30 layers of (1, 9, 512, 512)
q = slice(256, 512)                                          # queries 256-511: 256+ keys to choose from
print(f"SmolLM2-135M, 512 tokens, first token {tok.decode(ids[0, :1])!r}; queries 256-511, all 9 heads")
print(f"   {'layer':>5s} {'to token 0':>11s} {'to tokens 1-3':>14s} {'to last 60':>11s} {'uniform':>8s}")
for i in (0, 1, 2, 4, 8, 12, 16, 20, 24, 29):
    a = att[i][0, :, q]                                      # (9, 256, 512)
    last = torch.stack([a[:, j, j + 256 - 59:j + 257].sum(-1) for j in range(256)], 1)
    print(f"   {i:5d} {a[..., 0].mean():11.1%} {a[..., 1:4].sum(-1).mean():14.1%} "
          f"{last.mean():11.1%} {(1 / torch.arange(257, 513.).mean()):8.1%}")
share = torch.stack([att[i][0, :, q, 0].mean() for i in range(30)])
print(f"   mean over all 30 layers: {share.mean():.1%} of attention goes to token 0")
print(f"   layers where token 0 gets over half: {int((share > 0.5).sum())} of 30")
