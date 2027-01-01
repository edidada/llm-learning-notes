"""End-to-end mini RAG pipeline: chunk -> embed -> hybrid retrieve -> rerank -> prompt."""
from __future__ import annotations

from dataclasses import dataclass, field

from .chunking import chunk_text
from .embedding import HashingEmbedder
from .index import Bm25, SearchResult, VectorIndex
from .rerank import lexical_overlap_rerank


@dataclass
class RagContext:
    query: str
    citations: list[SearchResult] = field(default_factory=list)
    prompt: str = ""


def build_prompt(query: str, citations: list[SearchResult]) -> str:
    """Assemble the augmented prompt with explicit citation markers."""
    lines = [
        "你是严谨的知识库问答助手。请仅根据下列资料回答；资料不足时直接说明不知道。",
        "",
    ]
    for i, r in enumerate(citations, 1):
        src = r.metadata.get("doc_id", r.doc_id)
        lines.append(f"[{i}] (来源: {src}) {r.text}")
    lines += ["", f"问题: {query}", "回答:"]
    return "\n".join(lines)


class RagPipeline:
    def __init__(
        self,
        embedder=None,
        chunk_size: int = 120,
        overlap: int = 20,
        top_k: int = 4,
        hybrid_alpha: float = 0.5,
    ):
        self.embedder = embedder or HashingEmbedder(512)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.hybrid_alpha = hybrid_alpha
        self.vector_index = VectorIndex(self.embedder)
        self.bm25 = Bm25()

    def add_document(self, doc_id: str, text: str, metadata: dict | None = None) -> int:
        chunks = chunk_text(text, self.chunk_size, self.overlap)
        for i, chunk in enumerate(chunks):
            cid = f"{doc_id}#{i}"
            md = dict(metadata or {})
            md["doc_id"] = doc_id
            md["chunk_index"] = i
            self.vector_index.add(cid, chunk, md)
            self.bm25.add(cid, chunk, md)
        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        rerank_top_n: int | None = 2,
        filter_fn=None,
    ) -> list[SearchResult]:
        k = top_k or self.top_k
        vec = self.vector_index.search(query, top_k=k, filter_fn=filter_fn)
        kw = self.bm25.search(query, top_k=k, filter_fn=filter_fn)

        max_kw = max((r.score for r in kw), default=0.0) or 1.0
        merged: dict[str, dict] = {}
        for r in vec:
            merged[r.doc_id] = {
                "score": self.hybrid_alpha * (r.score + 1.0) / 2.0,
                "res": r,
            }
        for r in kw:
            norm = r.score / max_kw
            if r.doc_id in merged:
                merged[r.doc_id]["score"] += (1.0 - self.hybrid_alpha) * norm
            else:
                merged[r.doc_id] = {"score": (1.0 - self.hybrid_alpha) * norm, "res": r}

        fused = [
            SearchResult(e["res"].doc_id, e["score"], e["res"].text, e["res"].metadata)
            for e in merged.values()
        ]
        fused.sort(key=lambda r: (-r.score, r.doc_id))
        fused = fused[:k]
        if rerank_top_n is not None:
            return lexical_overlap_rerank(query, fused, top_n=rerank_top_n)
        return fused

    def build_context(self, query: str, **kwargs) -> RagContext:
        citations = self.retrieve(query, **kwargs)
        return RagContext(query=query, citations=citations, prompt=build_prompt(query, citations))
