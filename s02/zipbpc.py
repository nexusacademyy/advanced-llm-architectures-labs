"""A floor that needs no neural network: bits per character of general-purpose compressors
on the same 262,144 val characters the model is scored on."""
import bz2, lzma, os, sys, zlib
sys.path.insert(0, os.getcwd())
import data, metrics

ids, vocab = data.load("val")
raw = "".join(vocab[i] for i in ids[1:metrics.EVAL_CHARS + 1]).encode("ascii")
print(f"same slice: {len(raw):,} characters, 8 bits each as plain ASCII")
for name, z in (("zlib level 9 (gzip)", zlib.compress(raw, 9)),
                ("bz2 level 9", bz2.compress(raw, 9)),
                ("lzma preset 9 (xz)", lzma.compress(raw, preset=9))):
    print(f"{name:<22}{len(z):>9,} bytes   {8 * len(z) / len(raw):.3f} bits/char")
