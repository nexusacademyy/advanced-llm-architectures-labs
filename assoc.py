"""assoc.py - train a memory on associative recall, then test it on 10,000 fresh sequences."""
import sys, time, torch
import torch.nn.functional as F
sys.path.insert(0, ".")
from memory import SlotMemory, PairMemory, batch

torch.set_num_threads(8)


def run(name, steps=1500):
    torch.manual_seed(1337)
    g = torch.Generator().manual_seed(1337)
    m = PairMemory() if name == "pairs" else SlotMemory(int(name.split("-")[1]))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        k, v, q, y = batch(256, g)
        loss = F.cross_entropy(m(k, v, q), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if s in (1, 500, steps):
            print(f"  {name:9s} step {s:5d}  loss {loss.item():.3f}", flush=True)
    with torch.no_grad():
        k, v, q, y = batch(10000, torch.Generator().manual_seed(7))
        acc = (m(k, v, q).argmax(-1) == y).float().mean().item()
    torch.save(m.state_dict(), f"checkpoints/mem-{name}.pt")
    n = sum(p.numel() for p in m.parameters())
    mem = 2 * 8 * 32 if name == "pairs" else int(name.split("-")[1]) * 32   # pairs keep keys AND values
    return name, n, mem, acc, time.perf_counter() - t0


if __name__ == "__main__":
    rows = [run(n) for n in (sys.argv[1:] or ["slots-16", "slots-8", "slots-4", "pairs"])]
    print(f"\n  {'memory':9s} {'params':>7s} {'floats held':>12s} {'recall':>8s} {'seconds':>8s}")
    for name, n, mem, acc, sec in rows:
        print(f"  {name:9s} {n:7,d} {mem:12,d} {100 * acc:7.1f}% {sec:8.1f}")
    print("  chance is 1 in 16 = 6.2%")
