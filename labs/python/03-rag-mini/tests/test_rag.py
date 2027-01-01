"""Tests for the mini RAG pipeline components."""
from __future__ import annotations

import pytest

from llmlab_ragmini import (
    Bm25,
    HashingEmbedder,
    RagPipeline,
    SearchResult,
    VectorIndex,
    build_prompt,
    chunk_text,
    cosine,
    lexical_overlap_rerank,
)


DOCS = {
    "kv-cache": "KV Cache 是一种推理优化技术：把自注意力中已经算过的 Key 和 Value 缓存下来，生成新 token 时不需要重算前文，从而降低推理延迟。",
    "lora": "LoRA 是低秩适配的微调方法：冻结原模型权重，只训练两个低秩矩阵 A 和 B。",
    "rag": "RAG 是检索增强生成：先从知识库检索相关片段，再让大模型基于片段回答，缓解幻觉。",
    "weather": "今天合肥天气晴朗，气温 20 度。",
}


def test_chunk_text_overlap_and_bounds():
    text = "a" * 300
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    assert len(chunks) == 3
    assert all(len(c) <= 120 for c in chunks)
    assert chunks[0][-20:] == chunks[1][:20]  # overlap preserved
    assert chunk_text("   ", 100, 10) == []
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_hashing_embedder_similarity():
    emb = HashingEmbedder(1024)
    v1 = emb.embed("KV Cache 缓存 注意力 mechanisms")
    v2 = emb.embed("什么是 KV Cache 缓存")
    v3 = emb.embed("今天天气晴朗")
    assert len(v1) == 1024
    assert sum(x * x for x in v1) == pytest.approx(1.0, rel=1e-6)
    assert cosine(v1, v2) > cosine(v1, v3)
    assert cosine(v1, emb.embed("")) == 0.0


def test_vector_index_returns_expected_top_and_respects_filter():
    emb = HashingEmbedder(1024)
    index = VectorIndex(emb)
    for k, v in DOCS.items():
        index.add(k, v, {"lang": "zh", "internal": k in ("kv-cache", "lora")})

    results = index.search("什么是 KV Cache 缓存", top_k=2)
    assert results[0].doc_id == "kv-cache"
    assert len(results) == 2
    assert results[0].score >= results[1].score

    filtered = index.search("什么是 KV Cache", top_k=5, filter_fn=lambda md: md.get("internal"))
    assert {r.doc_id for r in filtered} == {"kv-cache", "lora"}


def test_bm25_prefers_keyword_match():
    bm25 = Bm25()
    for k, v in DOCS.items():
        bm25.add(k, v)
    results = bm25.search("LoRA 低秩", top_k=2)
    assert results[0].doc_id == "lora"
    assert results[0].score > 0


def test_rerank_promotes_term_coverage():
    query = "KV Cache 缓存"
    results = [
        SearchResult("noise", 0.95, "今天 天气 很 好", {}),
        SearchResult("answer", 0.40, "KV Cache 是一种 缓存 技术", {}),
    ]
    reranked = lexical_overlap_rerank(query, results, top_n=2)
    assert reranked[0].doc_id == "answer"


def test_pipeline_end_to_end_and_prompt():
    pipe = RagPipeline(chunk_size=120, overlap=20, top_k=4)
    total = 0
    for k, v in DOCS.items():
        total += pipe.add_document(k, v, {"internal": True})
    assert total == len(DOCS)

    ctx = pipe.build_context("什么是 KV Cache，它如何降低推理延迟", rerank_top_n=2)
    assert ctx.citations, "should retrieve something"
    assert ctx.citations[0].metadata["doc_id"] == "kv-cache"
    assert "[1]" in ctx.prompt
    assert "[2]" in ctx.prompt
    assert "问题: 什么是 KV Cache" in ctx.prompt

    filtered_ctx = pipe.build_context(
        "LoRA 低秩矩阵", rerank_top_n=3, filter_fn=lambda md: md["doc_id"] == "lora"
    )
    assert all(c.metadata["doc_id"] == "lora" for c in filtered_ctx.citations)


def test_build_prompt_structure():
    citations = [SearchResult("kv-cache#0", 0.9, "KV Cache 内容", {"doc_id": "kv-cache"})]
    prompt = build_prompt("问题 A", citations)
    assert "[1] (来源: kv-cache) KV Cache 内容" in prompt
    assert prompt.rstrip().endswith("回答:")
