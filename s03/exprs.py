"""exprs.py - tiny arithmetic expressions as binary trees: digits at the leaves, + or - at
every inner node, the answer is the value mod 10. Seeded, so every run builds the same sets."""
import random

OPS = "+-"


def make(depth, rng):
    """A random tree of EXACTLY this depth: one child always carries the full depth."""
    if depth == 0:
        return rng.randrange(10)
    deep, other = make(depth - 1, rng), make(rng.randrange(depth), rng)
    return (rng.choice(OPS),) + ((deep, other) if rng.random() < 0.5 else (other, deep))


def value(t):
    if isinstance(t, int):
        return t
    op, l, r = t
    return (value(l) + value(r)) % 10 if op == "+" else (value(l) - value(r)) % 10


def show(t):
    return str(t) if isinstance(t, int) else f"({show(t[1])}{t[0]}{show(t[2])})"


def depth(t):
    return 0 if isinstance(t, int) else 1 + max(depth(t[1]), depth(t[2]))


def size(t):
    return 1 if isinstance(t, int) else 1 + size(t[1]) + size(t[2])


def dataset(n, depths, seed):
    rng = random.Random(seed)
    return [make(rng.choice(depths), rng) for _ in range(n)]


def splits():
    """train and val: depths 1-5. deep: depths 6-8, never seen in training.
    A val or deep tree that also occurs in train is dropped, so no answer can be remembered."""
    train = dataset(20000, [1, 2, 3, 4, 5], 1)
    seen = {show(t) for t in train}
    val = [t for t in dataset(2000, [1, 2, 3, 4, 5], 2) if show(t) not in seen]
    deep = [t for t in dataset(1500, [6, 7, 8], 3) if show(t) not in seen]
    return train, val, deep
