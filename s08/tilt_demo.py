"""tilt_demo.py - why a tilted router stays tilted. One fresh layer with the tilt of MoETilt:
its share of picks, and the gradient each router score receives, with and without balance."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
from moe import MoE, MoETilt

torch.manual_seed(1337)
x = torch.randn(1, 512, 192)                      # unit scale, as a LayerNorm hands it over


def grads(aux_weight):
    torch.manual_seed(0)
    layer = MoE(192)
    layer.router.bias.data[:2] += MoETilt.tilt
    kept = []

    def keep(mod, inp, out):                      # hold on to the router's scores
        out.retain_grad()
        kept.append(out)
    layer.router.register_forward_hook(keep)
    loss = layer(x).square().mean() + aux_weight * layer.aux
    loss.backward()
    return layer, kept[0].grad.abs().mean(0)


layer, g = grads(0.0)
s = 100 * layer.picks / layer.picks.sum()
print(f"tilt +{MoETilt.tilt} on experts 0 and 1, 512 tokens, share of picks (%):")
print("   " + "  ".join(f"e{e} {v:4.1f}" for e, v in enumerate(s)))
print("gradient reaching each router score, mean |grad|, task loss only:")
print("   " + "  ".join(f"e{e} {v:.0e}" if v else f"e{e} 0" for e, v in enumerate(g)))
_, g = grads(0.01)
print("the same, with the balance loss at weight 0.01:")
print("   " + "  ".join(f"e{e} {v:.0e}" if v else f"e{e} 0" for e, v in enumerate(g)))
