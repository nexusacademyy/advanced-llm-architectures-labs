"""kv_proj.py - grouped-query attention in the weights: nine query heads, three key value heads."""
from kv_common import load

tok, model = load()
att = model.model.layers[0].self_attn
for n in ("q_proj", "k_proj", "v_proj"):
    w = getattr(att, n).weight
    print(f"layer 0 {n}  weight {tuple(w.shape)}   {w.shape[0] // 64} heads of 64")
print(f"num_key_value_groups = {att.num_key_value_groups}: each key value head serves 3 query heads")
