"""needle.py - a long haystack with one planted fact, rebuilt identically from a fixed seed."""
import random

WORDS = ("shipment ledger north depot audit filed crate pallet route weekly inventory "
         "checked signed counted moved stored invoice manifest dock review").split()


def haystack(n_lines=40000, seed=1337):
    rng = random.Random(seed)
    lines = [f"entry {i:05d}: " + " ".join(rng.choice(WORDS) for _ in range(6)) + "."
             for i in range(n_lines)]
    at = rng.randrange(n_lines // 4, 3 * n_lines // 4)
    lines[at] = f"entry {at:05d}: the budget code for project heron is K-7431."
    return "\n".join(lines), at


QUERY = "What is the budget code for project heron?"
EXPECTED = "K-7431"

if __name__ == "__main__":
    text, at = haystack()
    print(f"haystack {len(text):,} chars, {text.count(chr(10)) + 1:,} lines, "
          f"about {len(text) // 4:,} tokens at four chars a token")
    print(f"the planted line is entry {at:05d}")
    print("first two lines:")
    print("\n".join(text.splitlines()[:2]))
