"""scale.py - what Flat costs as the collection grows: measured on subsets, then the byte arithmetic."""
import statistics, time
import faiss, numpy as np

faiss.omp_set_num_threads(1)
E = np.load("data/rag/emb-bge.npy")
Q = E[::37][:100]                                    # 100 stored vectors as queries
d = E.shape[1]
print(f"{'vectors':>9}{'us/query':>10}   Flat, one thread, median of 3")
for n in (1000, 2000, len(E)):
    idx = faiss.IndexFlatIP(d)
    idx.add(E[:n])
    idx.search(Q[:10], 10)
    us = []
    for _ in range(3):
        t = time.perf_counter()
        for i in range(len(Q)):
            idx.search(Q[i:i + 1], 10)
        us.append((time.perf_counter() - t) / len(Q) * 1e6)
    print(f"{n:>9,}{statistics.median(us):>10.1f}")
print(f"\nFlat stores 4 bytes x {d} dims per vector = {4 * d:,} bytes")
print(f"  {len(E):,} vectors = {4 * d * len(E):,} bytes")
print(f"  1,000,000 vectors = {4 * d * 1_000_000:,} bytes (arithmetic, not measured)")
