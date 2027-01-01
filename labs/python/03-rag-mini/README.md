# Python 03 · rag-mini：从零实现 RAG 检索链路

> 对应 `docs/03-rag-and-vector-database.md`：Chunk → Embedding → 向量检索 / BM25 → 混合融合 → Rerank → 带引用的 Prompt。

## 目标

不用向量数据库也不用真实 embedding 模型（零第三方依赖），把 RAG 的**每一个环节**手写出来，理解它为什么这样设计、以及每个环节的接口长什么样。

| 环节 | 文件 | 说明 |
| --- | --- | --- |
| 切块 Chunk | `chunking.py` | 字符滑动窗口 + overlap |
| 向量化 Embedding | `embedding.py` | 特征哈希（md5 → 桶 + 符号）+ L2 归一化；接口与真实 embedding 模型一致 |
| 向量检索 | `index.py::VectorIndex` | 余弦相似度暴力检索，支持 metadata filter |
| 关键词检索 | `index.py::Bm25` | Okapi BM25（k1=1.5, b=0.75） |
| 混合融合 | `pipeline.py` | 向量分归一化 `(cos+1)/2` + BM25 按 max 归一化，加权 alpha 合成 |
| 重排 Rerank | `rerank.py` | 词项覆盖率重排（cross-encoder reranker 的替身） |
| 拼 Prompt | `pipeline.py::build_prompt` | 带 `[1] (来源: doc_id)` 引用标记 |

## 目录结构

```
03-rag-mini/
├── pyproject.toml
├── src/llmlab_ragmini/
│   ├── chunking.py     # chunk_text(text, chunk_size, overlap)
│   ├── embedding.py    # HashingEmbedder / tokenize
│   ├── index.py        # Document / SearchResult / cosine / VectorIndex / Bm25
│   ├── rerank.py       # lexical_overlap_rerank
│   ├── pipeline.py     # RagPipeline / RagContext / build_prompt
│   └── __main__.py     # 演示：4 篇小文档 + 一个 RAG 查询
└── tests/test_rag.py
```

## 测试验证的性质

1. **chunk**：长度上限、相邻块 overlap 恰好 20 字符、空文本返回空、非法参数抛错
2. **embedding**：输出维度正确、L2 范数为 1、相关文本余弦 > 无关文本、空文本零向量
3. **VectorIndex**：相似查询命中正确文档、结果按分数降序、metadata filter 生效
4. **BM25**：关键词 `LoRA 低秩` 命中 `lora` 文档
5. **Rerank**：高向量分但词项不覆盖的候选被覆盖率更高的候选挤下去
6. **端到端**：4 篇文档入索引，查询「什么是 KV Cache…」首条引用为 `kv-cache`，prompt 包含 `[1]`/`[2]` 引用标记

## 工业界对照

| 本实验 | 生产方案（2026-2027 主流） |
| --- | --- |
| `HashingEmbedder` | BGE-M3 / text-embedding-3 / Qwen3-Embedding 等神经 embedding 模型 |
| `VectorIndex` 暴力检索 | Qdrant / Milvus / pgvector，使用 HNSW 或 IVF 近似索引 |
| `Bm25` | Elasticsearch / OpenSearch 的 BM25 |
| 按 max 归一化加权 | Reciprocal Rank Fusion（RRF）或学习式融合 |
| 词项覆盖率 | Cross-Encoder reranker（bge-reranker 等），GPU 推理 |
| `build_prompt` 拼接 | 聊天模板 + 引用编号 + prompt 注入防护 |

> 同主题的 Rust 版索引见 `labs/rust/02-vector-search`，Java 版见 `labs/java/01-vector-index`。
