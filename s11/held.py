"""held.py - what each model carries forward while it reads, computed from its config.json, fp32.
pythia: a KV cache, 2 x layers x heads x head_dim x tokens x 4 bytes, growing with every token.
mamba: per layer an SSM state (intermediate x state_size) plus a conv window (intermediate x kernel)."""
from common import MODELS
from transformers import AutoConfig

p, m = AutoConfig.from_pretrained(MODELS["pythia"]), AutoConfig.from_pretrained(MODELS["mamba"])
hd = p.hidden_size // p.num_attention_heads
print(f"pythia  {p.num_hidden_layers} layers x {p.num_attention_heads} heads x head_dim {hd}")
print(f"mamba   {m.num_hidden_layers} layers x intermediate {m.intermediate_size} x "
      f"(state {m.state_size} + conv {m.conv_kernel})")
state = m.num_hidden_layers * m.intermediate_size * (m.state_size + m.conv_kernel) * 4
print(f"  tokens read   pythia KV cache   mamba state")
for n in (256, 512, 1024, 1536):
    kv = 2 * p.num_hidden_layers * p.num_attention_heads * hd * n * 4
    print(f"  {n:>11,}   {kv / 2**20:>9.1f} MiB   {state / 2**20:>7.1f} MiB   x{kv / state:.0f}")
