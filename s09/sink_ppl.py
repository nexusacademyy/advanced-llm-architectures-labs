"""sink_ppl.py - read 512 tokens through a 64-token cache: evict the oldest, or keep the first few."""
from kv_common import load, val_ids, cache_bytes
from sinks import stream_nll, dense_nll
import time, torch, transformers

tok, model = load()
print(f"torch {torch.__version__}   transformers {transformers.__version__}   threads {torch.get_num_threads()}")
N, W, B = 512, 64, 64
ids = val_ids(tok, N)
dense = dense_nll(model, ids)
t0 = time.perf_counter()
nll, kv = stream_nll(model, ids, [0, 1, 4], W)                 # three rows, one token at a time
secs = time.perf_counter() - t0
print(f"SmolLM2-135M, {N} held-out tokens, cache of {W} tokens; {secs:.0f} s for {N - 1} steps")
print("perplexity of each block of 64 predicted tokens:")
print(f"   {'':22s}" + "".join(f"{f'{i}-{i + B - 1}':>8s}" for i in range(1, N, B)) + f"{'65-511':>9s}")
for name, x in (("full cache (dense)", dense), ("window 64, no sinks", nll[0]),
                ("1 sink + 63 recent", nll[1]), ("4 sinks + 60 recent", nll[2])):
    blocks = "".join(f"{torch.exp(x[i:i + B].mean()).item():8.1f}" for i in range(0, N - 1, B))
    print(f"   {name:22s}{blocks}{torch.exp(x[W:].mean()).item():9.1f}")
print(f"first block identical to dense: {bool(torch.allclose(nll[:, :W], dense[None, :W], atol=1e-4))}")
print(f"cache at the end, windowed: {kv.get_seq_length():3d} tokens {cache_bytes(kv) // 3:12,} bytes per row")
print(f"cache at the end, full:     {N - 1:3d} tokens {(N - 1) * 46080:12,} bytes")
