"""Tree-LSTM against the plain recursive network: parameters, tensor by tensor."""
import os, sys
sys.path.insert(0, os.getcwd())
import recursive

n = lambda m: sum(p.numel() for p in m.parameters())
m = recursive.TreeLSTM()
for name, p in m.named_parameters():
    print(f"{name:<12}{str(tuple(p.shape)):<12}{p.numel():>7,}")
print(f"{'TOTAL':<24}{n(m):>7,}\n")
for d in (64, 168):
    r = n(recursive.RvNN(d=d))
    print(f"RvNN d={d:<4} {r:>7,} params   {r / n(m):.2f} x the Tree-LSTM")
