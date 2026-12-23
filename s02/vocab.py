"""Read the split back: the vocabulary, one round trip, and a leak check."""
import os, sys
sys.path.insert(0, os.getcwd())
import data

tr, vocab = data.load("train")
va, _ = data.load("val")
print(f"vocab ({len(vocab)}): {vocab!r}")
s = "Once upon a time"
ids = [vocab.index(c) for c in s]
print(f"encode {s!r} -> {ids}")
print(f"decode back       -> {''.join(vocab[i] for i in ids)!r}")
print(f"on disk: 1 byte per token   train.bin {os.path.getsize('data/train.bin'):,} bytes"
      f"   val.bin {os.path.getsize('data/val.bin'):,} bytes")
print(f"val share of characters     {len(va) / (len(tr) + len(va)):.3f}")
kept, _ = data.stories()
n_val = int(len(kept) * data.VAL_FRACTION)
seen = set(kept[:-n_val])
print(f"val stories also in train   {sum(s in seen for s in kept[-n_val:])}")
