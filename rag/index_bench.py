"""rag/index_bench.py - Flat, HNSW and IVF over the same chunk vectors: recall@10 against the
exact answer, microseconds per query (one query at a time, one thread, 3 repeats), bytes."""
import json, os, random, re, statistics, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "rag")
import faiss, numpy as np
from embed import load, encode

faiss.omp_set_num_threads(1)                       # per-query latency, not batch throughput
E = np.load("data/rag/emb-bge.npy")
N, d = E.shape
# 500 queries: the first sentence of 500 documented entries, drawn with a fixed seed
docs = [json.loads(l) for l in open("data/rag/pydocs.jsonl")]
firsts = [m.group(1).split("\n")[0] for x in docs
          for m in re.finditer(r"^## \S+?\(.*?\n\n(.+?[.!?])(?:\s|$)", x["text"], re.M | re.S)]
random.Random(1337).shuffle(firsts)
model = load("bge")
Q = encode(model, firsts[:500])
t = time.perf_counter()
for q in firsts[:50]:
    encode(model, [q])
enc_us = (time.perf_counter() - t) / 50 * 1e6
print(f"faiss {faiss.__version__}   vectors {N:,} x {d}   queries 500   k 10   threads 1\n")


def measure(index, label, k=10):
    index.search(Q[:20], k)                                          # warm-up
    us = []
    for _ in range(3):
        t = time.perf_counter()
        for i in range(len(Q)):
            index.search(Q[i:i + 1], k)
        us.append((time.perf_counter() - t) / len(Q) * 1e6)
    _, I = index.search(Q, k)
    rec = np.mean([len(set(I[i]) & set(TRUTH[i])) / k for i in range(len(Q))])
    size = len(faiss.serialize_index(index))
    spread = f"({min(us):.1f}-{max(us):.1f})"
    print(f"{label:<18}{rec:>10.3f}{statistics.median(us):>10.1f}  {spread:<14}{size:>12,}")


flat = faiss.IndexFlatIP(d)                          # exact: every vector, every query
flat.add(E)
_, TRUTH = flat.search(Q, 10)
print(f"{'index':<18}{'recall@10':>10}{'us/query':>10}  {'(3 repeats)':<14}{'bytes':>12}")
measure(flat, "Flat")
hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)       # graph, 32 links per node
hnsw.add(E)
for ef in (16, 64, 256):
    hnsw.hnsw.efSearch = ef
    measure(hnsw, f"HNSW32 ef {ef}")
# 64 lists, found by k-means over the vectors themselves: IVF must be trained
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, 64, faiss.METRIC_INNER_PRODUCT)
ivf.train(E)
ivf.add(E)
for p in (1, 4, 16):
    ivf.nprobe = p
    measure(ivf, f"IVF64 nprobe {p}")
print(f"\nencoding ONE query with bge-small: {enc_us:,.0f} us")
