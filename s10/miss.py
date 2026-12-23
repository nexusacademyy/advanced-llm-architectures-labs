"""miss.py - one question, exact top 5 against IVF with nprobe 1: what a miss looks like."""
import json, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "rag")
import faiss, numpy as np
from embed import load, encode

faiss.omp_set_num_threads(1)
E = np.load("data/rag/emb-bge.npy")
chunks = [json.loads(l) for l in open("data/rag/chunks-headings.jsonl")]
q = sys.argv[1]
Q = encode(load("bge"), [q])
flat = faiss.IndexFlatIP(E.shape[1]); flat.add(E)
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(E.shape[1]), E.shape[1], 64, faiss.METRIC_INNER_PRODUCT)
ivf.train(E); ivf.add(E); ivf.nprobe = 1
_, lists = ivf.quantizer.search(E, 1)                     # the list every chunk was filed under
_, qlist = ivf.quantizer.search(Q, 1)
S, F = flat.search(Q, 5)
_, V = ivf.search(Q, 5)
print(f"question: {q}   (IVF searches list {qlist[0][0]} only)\n")
print(f"{'exact top 5':<52}{'score':>7}{'list':>6}  IVF nprobe 1")
for s, j in zip(S[0], F[0]):
    print(f"{chunks[j].split(chr(10))[0][:50]:<52}{s:>7.3f}{lists[j][0]:>6}  {'found' if j in V[0] else 'MISSED'}")
