"""BM25 (Okapi) keyword search, implemented from scratch so every term of the formula is visible.

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

idf uses the Lucene/BM25+ form log(1 + (N - n_t + 0.5) / (n_t + 0.5)), which is always positive,
so very common terms add a little rather than subtracting.
"""

from __future__ import annotations

import math
import threading
from collections import Counter
from typing import Iterable

from app.text_utils import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._lock = threading.RLock()
        self._ids: list[str] = []
        self._tfs: list[Counter] = []
        self._lengths: list[int] = []
        self._postings: dict[str, list[int]] = {}
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0

    def __len__(self) -> int:
        return len(self._ids)

    def build(self, docs: Iterable[tuple[str, str]]) -> None:
        """(Re)build the index from (id, text) pairs."""
        ids, tfs, lengths = [], [], []
        postings: dict[str, list[int]] = {}
        for i, (doc_id, text) in enumerate(docs):
            tokens = tokenize(text)
            tf = Counter(tokens)
            ids.append(doc_id)
            tfs.append(tf)
            lengths.append(len(tokens))
            for term in tf:
                postings.setdefault(term, []).append(i)
        n = len(ids)
        idf = {t: math.log(1.0 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in postings.items()}
        with self._lock:
            self._ids, self._tfs, self._lengths = ids, tfs, lengths
            self._postings, self._idf = postings, idf
            self._avgdl = (sum(lengths) / n) if n else 0.0

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        terms = set(tokenize(query))
        with self._lock:
            if not self._ids or not terms or top_k <= 0:
                return []
            scores: dict[int, float] = {}
            avgdl = self._avgdl or 1.0
            for term in terms:
                postings = self._postings.get(term)
                if not postings:
                    continue
                idf = self._idf[term]
                for i in postings:
                    tf = self._tfs[i][term]
                    norm = self.k1 * (1.0 - self.b + self.b * self._lengths[i] / avgdl)
                    scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1.0) / (tf + norm)
            ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
            return [(self._ids[i], score) for i, score in ranked]
