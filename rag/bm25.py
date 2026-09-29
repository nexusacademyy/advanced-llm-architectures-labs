"""rag/bm25.py - Okapi BM25 over the chunks, in plain Python: words, not vectors."""
import math, re
from collections import Counter, defaultdict


def words(text):
    # lower case, split on anything not a letter or digit: set_progress_handler -> 3 words
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.len = [len(words(d)) for d in docs]
        self.avg = sum(self.len) / len(docs)
        self.post = defaultdict(dict)                     # word -> {doc: count}
        for i, d in enumerate(docs):
            for w, n in Counter(words(d)).items():
                self.post[w][i] = n
        N = len(docs)
        self.idf = {w: math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5))
                    for w, p in self.post.items()}

    def search(self, query, k=10):
        score = defaultdict(float)
        for w in set(words(query)):
            for i, n in self.post.get(w, {}).items():
                norm = n + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                score[i] += self.idf[w] * n * (self.k1 + 1) / norm
        return sorted(score, key=score.get, reverse=True)[:k]
