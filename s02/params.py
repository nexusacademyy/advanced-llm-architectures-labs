"""Build the baseline and count its parameters, part by part."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import data
from attn import TinyLM

_, vocab = data.load("train")
torch.manual_seed(1337)
m = TinyLM(len(vocab))
print(f"TinyLM(vocab={len(vocab)}, d=192, n_layer=4, n_head=6, ctx=256)   torch {torch.__version__}")
n = lambda mod: sum(p.numel() for p in mod.parameters())
b = m.blocks[0]
print(f"  token embedding     {n(m.tok):>10,}   {len(vocab)} x 192")
print(f"  position embedding  {n(m.pos):>10,}   256 x 192")
print(f"  one block           {n(b):>10,}")
print(f"    attention           {n(b.attn):>10,}   qkv 192 x 576 + proj 192 x 192, with biases")
print(f"    mlp                 {n(b.mlp):>10,}   192 -> 768 -> 192")
print(f"    two layer norms     {n(b.ln1) + n(b.ln2):>10,}")
print(f"  four blocks         {4 * n(b):>10,}")
print(f"  final norm + head   {n(m.ln_f) + n(m.head):>10,}")
print(f"  TOTAL               {n(m):>10,}")
