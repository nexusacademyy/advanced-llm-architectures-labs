"""rag/search.py - three retrievers over the same chunks: lexical, dense, and the two fused."""
import json, os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faiss, numpy as np
from bm25 import BM25
from embed import load, encode

CHUNKS = [json.loads(l) for l in open("data/rag/chunks-headings.jsonl")]
E = np.load("data/rag/emb-bge.npy")
FLAT = faiss.IndexFlatIP(E.shape[1]); FLAT.add(E)        # the exact index lab ninety chose
LEX = BM25(CHUNKS)
MODEL = load("bge")


def lexical(q, k=10):
    return LEX.search(q, k)


def dense(q, k=10):
    _, I = FLAT.search(encode(MODEL, [q]), k)
    return [int(i) for i in I[0]]


def rrf(rankings, k=60, top=10):
    # Cormack, Clarke and Buettcher 2009: score = sum over rankers of 1 / (k + rank)
    score = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=score.get, reverse=True)[:top]


def hybrid(q, k=10, depth=50):
    return rrf([lexical(q, depth), dense(q, depth)], top=k)
