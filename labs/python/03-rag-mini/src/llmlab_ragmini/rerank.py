"""A lexical-coverage reranker (stand-in for a cross-encoder rerank model)."""
from __future__ import annotations

from .embedding import tokenize
from .index import SearchResult


def lexical_overlap_rerank(
    query: str, results: list[SearchResult], top_n: int = 2
) -> list[SearchResult]:
    """Re-order candidates by query-term coverage in the chunk.

    Production rerankers (e.g. bge-reranker / cross-encoder) score (query, chunk)
    pairs jointly with a transformer. The interface is identical: take top-k
    candidates from the retriever and return a shorter, better-ordered list.
    """
    q_terms = set(tokenize(query))

    def coverage(r: SearchResult) -> float:
        if not q_terms:
            return 0.0
        terms = set(tokenize(r.text))
        return len(q_terms & terms) / len(q_terms)

    ranked = sorted(results, key=lambda r: (-coverage(r), -r.score, r.doc_id))
    return ranked[:top_n]
