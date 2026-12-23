"""gr_load.py - over 2,048 validation tokens, how evenly each layer spread its picks across 32 experts.
An even share is 1/32 of the picks. Reads the recorded choices; loads no model."""
import torch
from gr_common import ROUTES

r = torch.load(ROUTES)
idx, mass = r["val_idx"].long(), r["val_mass"].float()
print(f"{idx.shape[1]:,} validation tokens, 8 of 32 experts each: busiest and quietest expert as a multiple")
print("of an even share, idle = experts under a tenth of one, kept = router probability the top 8 held")
print("layer  busiest  quietest  idle   kept     " * 2)
rows = []
for L in range(idx.shape[0]):
    share = torch.bincount(idx[L].flatten(), minlength=32).float() / idx[L].numel() * 32
    rows.append(f"{L + 1:>5}  {share.max():6.2f}x  {share.min():7.2f}x  {int((share < 0.1).sum()):>4}"
                f"  {100 * mass[L].mean():4.0f} %")
for a, b in zip(rows[:12], rows[12:]):
    print(a + "     " + b)
