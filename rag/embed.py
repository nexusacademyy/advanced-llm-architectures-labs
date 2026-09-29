"""rag/embed.py [bge|minilm] - encode every chunk once, on the CPU, into one float32 matrix."""
import json, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the models are in the local cache
import numpy as np, torch, transformers
transformers.logging.disable_progress_bar()
transformers.logging.set_verbosity_error()
from sentence_transformers import SentenceTransformer

MODELS = {"bge": "BAAI/bge-small-en-v1.5", "minilm": "sentence-transformers/all-MiniLM-L6-v2"}
CHUNKS = "data/rag/chunks-headings.jsonl"


def load(key="bge"):
    return SentenceTransformer(MODELS[key], device="cpu")


def encode(model, texts, batch_size=32):
    # unit length, so a dot product IS the cosine similarity
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True).astype("float32")


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "bge"
    torch.set_num_threads(8)
    chunks = [json.loads(l) for l in open(CHUNKS)]
    model = load(key)
    t = time.perf_counter()
    E = encode(model, chunks)
    dt = time.perf_counter() - t
    np.save(f"data/rag/emb-{key}.npy", E)
    norms = np.linalg.norm(E, axis=1)
    print(f"model {MODELS[key]}   torch threads {torch.get_num_threads()}")
    print(f"chunks {len(chunks):,} from {CHUNKS}")
    print(f"encoded in {dt:.1f} s = {len(chunks) / dt:.1f} chunks/s")
    print(f"matrix {E.shape} {E.dtype} = {E.nbytes:,} bytes -> data/rag/emb-{key}.npy")
    print(f"norms min {norms.min():.4f} max {norms.max():.4f}")
