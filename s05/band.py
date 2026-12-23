"""band.py - what a sliding window lets each position see, and how far four layers reach."""
import os, sys
sys.path.insert(0, os.getcwd())
import swa

T, W = 12, 4
m = swa.band_mask(T, W)
print(f"band_mask(T={T}, window={W})   # = can attend   . = masked")
print("        keys " + "".join(f"{j % 10}" for j in range(T)))
for i in range(T):
    print(f"query {i:>2}     " + "".join("." if m[i, j] else "#" for j in range(T)))
print()
print("reach after 4 layers = 4 x (window - 1) + 1 characters, context 256")
for w in (16, 64, 256):
    r = 4 * (w - 1) + 1
    print(f"  window {w:>3}: one layer {w:>3}   four layers {min(r, 256):>3}"
          + ("   (capped by the context)" if r > 256 else ""))
