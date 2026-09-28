"""data.py - the one corpus every architecture in archlab trains and is measured on.
TinyStoriesV2-GPT4-valid.txt (roneneldan/TinyStories, CDLA-Sharing-1.0), pinned by sha256.
Character level: one token per character. A story goes to train or to val, never both."""
import hashlib, json, os
import numpy as np

SRC = os.path.expanduser("~/ra/data/TinyStoriesV2-GPT4-valid.txt")
PIN = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
FIX = {"“": '"', "”": '"', "‘": "'", "’": "'",
       "–": "-", "—": "-", "…": "..."}
VAL_FRACTION = 0.1


def stories():
    raw = open(SRC, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == PIN, "not the pinned corpus"
    parts = [s.strip() for s in raw.decode("utf-8").split("<|endoftext|>")]
    kept, dropped = [], {"opens mid-story": 1, "empty": 0, "non-ASCII after fixes": 0}
    for s in parts[1:]:                      # parts[0] starts mid-sentence
        for a, b in FIX.items():
            s = s.replace(a, b)
        if not s:
            dropped["empty"] += 1
        elif not s.isascii():
            dropped["non-ASCII after fixes"] += 1
        else:
            kept.append(s)
    return kept, dropped


def build(out="data"):
    kept, dropped = stories()
    n_val = int(len(kept) * VAL_FRACTION)
    train, val = "\n\n".join(kept[:-n_val]), "\n\n".join(kept[-n_val:])
    chars = sorted(set(train) | set(val))
    stoi = {c: i for i, c in enumerate(chars)}
    assert set(val) <= set(train), "a val character never seen in train"
    os.makedirs(out, exist_ok=True)
    for name, text in (("train", train), ("val", val)):
        np.array([stoi[c] for c in text], dtype=np.uint8).tofile(f"{out}/{name}.bin")
    meta = {"source": os.path.basename(SRC), "sha256": PIN, "vocab": "".join(chars),
            "train_stories": len(kept) - n_val, "val_stories": n_val,
            "train_chars": len(train), "val_chars": len(val)}
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    return meta, dropped


def load(split, out="data"):
    """The token ids of one split, and the vocabulary that decodes them."""
    meta = json.load(open(f"{out}/meta.json"))
    return np.fromfile(f"{out}/{split}.bin", dtype=np.uint8), meta["vocab"]


if __name__ == "__main__":
    meta, dropped = build()
    print(f"stories kept   {meta['train_stories'] + meta['val_stories']:>7,}")
    for why, n in dropped.items():
        print(f"  dropped      {n:>7,}   {why}")
    print(f"vocabulary     {len(meta['vocab']):>7}   characters")
    for sp in ("train", "val"):
        print(f"{sp:<15}{meta[sp + '_stories']:>7,} stories  {meta[sp + '_chars']:>11,} chars")
    ids, vocab = load("val")
    print("val decodes to", repr("".join(vocab[i] for i in ids[:60])))
