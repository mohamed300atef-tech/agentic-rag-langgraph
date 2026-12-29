"""Hybrid retriever: BM25 (keywords) + TF-IDF cosine (soft matching), fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from agentic_rag.corpus import Chunk

_TOKEN = re.compile(r"[a-z0-9_]+")
STOP = set("a an the is are was be to of in on for and or how do does i you we it can with what when why which my your this that".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.tfidf.fit_transform([c.text for c in chunks])

    def rank_bm25(self, query: str) -> np.ndarray:
        return np.argsort(-self.bm25.get_scores(tokenize(query)))

    def rank_tfidf(self, query: str) -> np.ndarray:
        scores = (self.matrix @ self.tfidf.transform([query]).T).toarray().ravel()
        return np.argsort(-scores)

    def rank_hybrid(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.chunks))
        for ranking in (self.rank_bm25(query), self.rank_tfidf(query)):
            fused[ranking] += 1.0 / (self.rrf_k + np.arange(1, len(ranking) + 1))
        return np.argsort(-fused)

    def search(self, query: str, k: int = 4, method: str = "hybrid") -> list[Chunk]:
        ranking = {"bm25": self.rank_bm25, "tfidf": self.rank_tfidf, "hybrid": self.rank_hybrid}[method](query)
        return [self.chunks[i] for i in ranking[:k]]
