"""causal_check.py - two checks before anything is trained: the layer never looks ahead, and
the whole model has the baseline's parameter budget."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import attn, data, ssm

torch.manual_seed(0)
m = ssm.SelectiveSSM(192).eval()
x = torch.randn(1, 64, 192)
x2 = x.clone()
x2[0, 40] += 1.0                                # change ONE input, at position 40
with torch.no_grad():
    y, y2 = m(x), m(x2)
same = (y[0, :40] - y2[0, :40]).abs().max().item()
print(f"positions 0-39 after changing position 40:  max change {same:.1e}   "
      f"unchanged: {same == 0.0}")
print(f"position 40 itself:                         changed: {bool((y[0, 40] != y2[0, 40]).any())}")
_, vocab = data.load("train")
p_attn = sum(p.numel() for p in attn.TinyLM(len(vocab)).parameters())
p_ssm = sum(p.numel() for p in ssm.MambaLM(len(vocab)).parameters())
print(f"attn  TinyLM   {p_attn:>10,} params")
print(f"ssm   MambaLM  {p_ssm:>10,} params   {100 * (p_ssm / p_attn - 1):+.1f} % against attn")
