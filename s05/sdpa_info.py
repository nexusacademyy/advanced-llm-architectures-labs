"""sdpa_info.py - which scaled_dot_product_attention backends exist on THIS machine, and which
one PyTorch picks for our shapes when we do not tell it."""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

print(f"torch {torch.__version__}   cpu capability {torch.backends.cpu.get_cpu_capability()}   "
      f"threads {torch.get_num_threads()}   cuda {torch.cuda.is_available()}")
torch.manual_seed(0)
q, k, v = (torch.randn(4, 6, 1024, 32) for _ in range(3))
choice = SDPBackend(torch._fused_sdp_choice(q, k, v, is_causal=True))
print(f"default choice for (4, 6, 1024, 32), causal: {choice.name}")
ref = None
for be in (SDPBackend.MATH, SDPBackend.FLASH_ATTENTION,
           SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION):
    try:
        with sdpa_kernel(be):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = out if ref is None else ref
        print(f"  {be.name:<20} runs     max diff from MATH {(out - ref).abs().max().item():.1e}")
    except RuntimeError as e:
        print(f"  {be.name:<20} refused  \"{str(e).split(' for ')[0]}\"")
