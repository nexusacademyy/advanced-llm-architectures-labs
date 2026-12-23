"""slots.py - where does each key write? The trained slot memories, key by key."""
import sys, torch
sys.path.insert(0, ".")
from memory import SlotMemory, KEYS

for n in (16, 8):
    m = SlotMemory(n)
    m.load_state_dict(torch.load(f"checkpoints/mem-slots-{n}.pt"))
    with torch.no_grad():
        w = m.address(torch.arange(KEYS))
    top, slot = w.max(-1)
    print(f"slots-{n}: the slot each key writes to, and the share of it that lands there")
    print("  key   " + " ".join(f"{k:4d}" for k in range(KEYS)))
    print("  slot  " + " ".join(f"{s:4d}" for s in slot.tolist()))
    print("  share " + " ".join(f"{t:4.2f}" for t in top.tolist()))
    used = len(set(slot.tolist()))
    print(f"  16 keys in {used} of {n} slots\n")
