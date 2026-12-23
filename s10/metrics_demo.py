"""metrics_demo.py - the three metrics on rankings small enough to check by hand."""
import sys
sys.path.insert(0, "rag")
from metrics import recall_at, reciprocal_rank, ndcg_at

cases = [("answer at rank 1", [7, 1, 2, 3], {7}), ("answer at rank 3", [1, 2, 7, 3], {7}),
         ("answer at rank 11", list(range(10, 20)) + [7], {7}), ("two answers, ranks 1 and 4", [7, 1, 2, 8], {7, 8})]
print(f"{'ranking':<28}{'recall@1':>9}{'recall@10':>10}{'RR':>7}{'nDCG@10':>9}")
for name, ranked, rel in cases:
    print(f"{name:<28}{recall_at(ranked, rel, 1):>9.2f}{recall_at(ranked, rel, 10):>10.2f}"
          f"{reciprocal_rank(ranked, rel):>7.3f}{ndcg_at(ranked, rel):>9.3f}")
