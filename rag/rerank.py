"""rag/rerank.py - a cross-encoder reads question and chunk TOGETHER and scores the pair."""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import transformers
transformers.logging.disable_progress_bar()
transformers.logging.set_verbosity_error()
from sentence_transformers import CrossEncoder

NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"          # Apache-2.0, 22.7 M parameters
CE = CrossEncoder(NAME, device="cpu")


def rerank(q, candidates, chunks, k=10):
    scores = CE.predict([(q, chunks[i]) for i in candidates], batch_size=32)
    order = sorted(range(len(candidates)), key=lambda j: -scores[j])
    return [candidates[j] for j in order[:k]]
