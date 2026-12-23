"""threads_attn.py - the same FLASH call at T = 2048 with 1, 2, 4 and 8 threads."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
from torch.nn.attention import SDPBackend
from time_attn import ms, sdpa

print(f"{'threads':>7} {'flash ms':>9} {'math ms':>9}")
for n in (1, 2, 4, 8):
    torch.set_num_threads(n)
    print(f"{n:>7} {ms(sdpa(SDPBackend.FLASH_ATTENTION), 2048):>9.1f} {ms(sdpa(SDPBackend.MATH), 2048):>9.1f}")
