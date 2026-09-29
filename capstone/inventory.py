"""capstone/inventory.py - every checkpoint the comparison will read, checked before it is read."""
import sys
sys.path.insert(0, ".")
import torch
import data
from bench import BUDGET
from candidates import CANDIDATES

SEEDS = [1337, 1, 2]


def path(arch, seed):
    return f"checkpoints/{arch}.pt" if seed == 1337 else f"checkpoints/{arch}-s{seed}.pt"


if __name__ == "__main__":
    good = 0
    print(f"{'checkpoint':<28} {'seed':>5} {'steps':>6}  {'batch':<9} corpus")
    for a in CANDIDATES:
        for s in SEEDS:
            ck = torch.load(path(a, s))
            fine = ck["steps"] == BUDGET and ck["corpus_sha256"] == data.PIN and ck["seed"] == s
            good += fine
            b = "x".join(map(str, ck["batch"]))
            print(f"{path(a, s):<28} {ck['seed']:>5} {ck['steps']:>6}  {b:<9} "
                  f"{ck['corpus_sha256'][:12]}  {'ok' if fine else 'REFUSED'}")
    print(f"{good} of {len(CANDIDATES) * len(SEEDS)} checkpoints: {BUDGET} steps, "
          f"pinned corpus {data.PIN[:12]}, seed as named")
