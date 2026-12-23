"""rag/metrics.py - three ways to score a ranked list against the labelled answers."""
import math


def recall_at(ranked, rel, k):
    # what share of the right chunks made it into the top k
    return len(rel & set(ranked[:k])) / len(rel)


def reciprocal_rank(ranked, rel, k=10):
    # 1 / rank of the FIRST right chunk; 0 if none in the top k. Averaged: MRR
    for r, d in enumerate(ranked[:k], start=1):
        if d in rel:
            return 1.0 / r
    return 0.0


def ndcg_at(ranked, rel, k=10):
    # gain 1 per right chunk, discounted by log2(1 + rank), divided by the best possible ordering
    dcg = sum(1.0 / math.log2(1 + r) for r, d in enumerate(ranked[:k], start=1) if d in rel)
    ideal = sum(1.0 / math.log2(1 + r) for r in range(1, min(len(rel), k) + 1))
    return dcg / ideal
