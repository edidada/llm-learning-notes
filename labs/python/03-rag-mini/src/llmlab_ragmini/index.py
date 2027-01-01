"""Vector index (cosine) + BM25 keyword index — the two retrievers of RAG."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .embedding import tokenize


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    doc_id: str
    score: float
    text: str
    metadata: dict = field(default_factory=dict)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class VectorIndex:
    """Brute-force exact nearest-neighbour search over dense vectors."""

    def __init__(self, embedder):
        self.embedder = embedder
        self._docs: list[Document] = []
        self._vecs: list[list[float]] = []

    def add(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        self._docs.append(Document(doc_id, text, dict(metadata or {})))
        self._vecs.append(self.embedder.embed(text))

    def __len__(self) -> int:
        return len(self._docs)

    def search(self, query: str, top_k: int = 3, filter_fn=None) -> list[SearchResult]:
        qv = self.embedder.embed(query)
        scored: list[SearchResult] = []
        for doc, vec in zip(self._docs, self._vecs):
            if filter_fn is not None and not filter_fn(doc.metadata):
                continue
            scored.append(SearchResult(doc.doc_id, cosine(qv, vec), doc.text, doc.metadata))
        scored.sort(key=lambda r: (-r.score, r.doc_id))
        return scored[:top_k]


class Bm25:
    """Okapi BM25 keyword retriever (the sparse half of hybrid search)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._docs: list[Document] = []
        self._tfs: list[dict[str, int]] = []
        self._doc_len: list[int] = []
        self._df: dict[str, int] = {}

    def add(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        toks = tokenize(text)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        for t in tf:
            self._df[t] = self._df.get(t, 0) + 1
        self._docs.append(Document(doc_id, text, dict(metadata or {})))
        self._tfs.append(tf)
        self._doc_len.append(len(toks))

    def __len__(self) -> int:
        return len(self._docs)

    def search(self, query: str, top_k: int = 3, filter_fn=None) -> list[SearchResult]:
        n = len(self._docs)
        if n == 0:
            return []
        avgdl = sum(self._doc_len) / n
        q_terms = set(tokenize(query))
        results: list[SearchResult] = []
        for i, doc in enumerate(self._docs):
            if filter_fn is not None and not filter_fn(doc.metadata):
                continue
            score = 0.0
            for term in q_terms:
                tf = self._tfs[i].get(term, 0)
                if tf == 0:
                    continue
                df = self._df[term]
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * self._doc_len[i] / avgdl)
                score += idf * tf * (self.k1 + 1.0) / denom
            if score > 0.0:
                results.append(SearchResult(doc.doc_id, score, doc.text, doc.metadata))
        results.sort(key=lambda r: (-r.score, r.doc_id))
        return results[:top_k]
