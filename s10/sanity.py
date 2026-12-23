"""sanity.py - four plain-English questions, the top chunk from each model (dot product = cosine)."""
import json, os
os.environ["HF_HUB_OFFLINE"] = "1"
import sys; sys.path.insert(0, "rag")
import numpy as np
from embed import MODELS, CHUNKS, load, encode

chunks = [json.loads(l) for l in open(CHUNKS)]
QS = ["copy a whole directory tree to a new place", "how do I get a logger by name",
      "run a shell command and capture its output", "read a CSV file row by row as dictionaries"]
for key, mid in MODELS.items():
    E = np.load(f"data/rag/emb-{key}.npy")
    S = encode(load(key), QS) @ E.T
    print(f"--- {mid}")
    for q, row in zip(QS, S):
        j = int(np.argmax(row))
        print(f"  {q[:44]:<44} {row[j]:.3f}  {chunks[j].split(chr(10))[0][:44]}")
