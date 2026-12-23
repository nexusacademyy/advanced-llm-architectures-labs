"""select_trained.py - is the trained model actually selective? delta is the step size each
character chooses: large = overwrite the state, small = keep it. Mean over the 12 heads of the
first layer, measured on the first 65,536 val characters."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch
import torch.nn.functional as F
import bench, data

_, vocab = data.load("train")
m = bench.checkpoint("ssm", "checkpoints/ssm.pt", vocab).eval()
layer = m.blocks[0].ssm
seen = {}
layer.register_forward_hook(lambda mod, i, o: seen.update(x=i[0]))


def deltas(ids):
    with torch.no_grad():
        m(ids)
        x, t = seen["x"], ids.size(1)
        xs, _ = layer.in_proj(x).chunk(2, dim=-1)
        xs = F.silu(layer.conv(xs.transpose(1, 2))[..., :t].transpose(1, 2))
        dt = layer.x_proj(xs)[..., -layer.h:]
        return F.softplus(dt + layer.dt_bias).mean(-1)          # (b, t): mean over heads


ids = torch.from_numpy(data.load("val")[0][:1 << 16].astype("int64")).view(-1, 256)
d = torch.cat([deltas(b) for b in ids.split(64)]).flatten()
flat = ids.flatten()
mean = {vocab[c]: d[flat == c].mean().item() for c in flat.unique().tolist()
        if (flat == c).sum() >= 200}
order = sorted(mean, key=mean.get)
show = lambda cs: "  ".join(f"{repr(c)} {mean[c]:.3f}" for c in cs)
print(f"mean delta over all characters: {d.mean().item():.3f}")
print("smallest delta (keep the state):   ", show(order[:5]))
print("largest delta (overwrite it):      ", show(order[-5:]))
