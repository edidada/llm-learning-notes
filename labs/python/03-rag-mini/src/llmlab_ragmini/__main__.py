"""Demo: build a tiny knowledge base and run one RAG query."""
from __future__ import annotations

from .pipeline import RagPipeline

DOCS = {
    "kv-cache": "KV Cache 是一种推理优化技术：把自注意力中已经算过的 Key 和 Value 缓存下来，"
    "生成每个新 token 时不需要重算前文，从而显著降低推理延迟，代价是显存占用随上下文增长。",
    "lora": "LoRA 是低秩适配的微调方法：冻结原模型权重，只训练两个低秩矩阵 A 和 B，"
    "参数量通常不到原模型的百分之一，显存友好且可以插拔切换。",
    "rag": "RAG 是检索增强生成：先从知识库检索相关片段，再让大模型基于这些片段回答，"
    "可以缓解知识过时和幻觉问题。",
    "weather": "今天合肥天气晴朗，气温 20 度，适合出门散步。",
}


def main() -> None:
    pipe = RagPipeline(chunk_size=80, overlap=10, top_k=4)
    for doc_id, text in DOCS.items():
        pipe.add_document(doc_id, text)

    query = "什么是 KV Cache，它为什么能降低推理延迟？"
    ctx = pipe.build_context(query, rerank_top_n=2)
    print(f"[rag-mini] query: {query}")
    for i, r in enumerate(ctx.citations, 1):
        print(f"  [{i}] {r.doc_id} score={r.score:.4f}")
    print("--- prompt ---")
    print(ctx.prompt)


if __name__ == "__main__":
    main()
