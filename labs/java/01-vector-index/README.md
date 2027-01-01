# Java 01 · 向量索引 + BM25 + RRF 混合检索（Maven，Java 21）

> 对应 `docs/03-rag-and-vector-database.md`。这是给 Java 背景的同学准备的对照实现：同一个「向量检索」主题，分别用 Rust（`labs/rust/02-vector-search`）与 Java 各写一遍。

## 模块一览

| 类 | 作用 | 对应生产组件 |
| --- | --- | --- |
| `VectorMath` | 点积 / 范数 / 余弦相似度 / 维度校验 | — |
| `Neighbor`（record） | `id + score` 命中结果 | Qdrant `ScoredPoint` |
| `FlatIndex` | 暴力精确 top-k（余弦降序，id 字典序打破平局） | 暴力检索 baseline |
| `IvfFlatIndex` | k-means 聚类 + 倒排列表，`search(q, k, nprobe)` | IVF-Flat 索引 |
| `Bm25Index` | Okapi BM25（k1=1.5, b=0.75），正则切词（英文词 + 单个汉字） | Elasticsearch BM25 |
| `Rrf` | 倒数排名融合 `Σ 1/(k+rank+1)`，k 默认 60 | 混合检索融合器 |
| `HybridRetriever` | FlatIndex + BM25 加权融合（向量分 `(cos+1)/2` 归一化，BM25 按最大值归一化），`alpha` 默认 0.5 | 混合检索 |

## 目录结构

```
01-vector-index/
├── pom.xml                          # Maven 构建：Java 21 + JUnit 5 + Surefire
├── src/main/java/io/github/edidada/llm/vector/
│   ├── VectorMath.java
│   ├── Neighbor.java
│   ├── FlatIndex.java
│   ├── IvfFlatIndex.java
│   ├── Bm25Index.java
│   ├── Rrf.java
│   └── HybridRetriever.java
├── src/test/java/io/github/edidada/llm/vector/VectorSearchTest.java
└── README.md
```

## 测试（JUnit 5，6 个用例）

1. `cosineBasics`：同向 1 / 正交 0 / 反向 -1 / 零向量 0 / 维度不一致抛 `IllegalArgumentException`
2. `flatIndexReturnsTopK`：top-2 顺序正确、分数降序、k 大于库大小不报错
3. `ivfWithFullProbeEqualsFlat`：`nprobe == nlist` 时结果集合（`record equals`）与 Flat 完全一致；`nprobe=1` 命中簇内 top-1
4. `bm25PrefersKeywordMatch`：查询「LoRA 低秩」命中 `lora`
5. `rrfFusion`：两路排序 `[a,b,c]` 与 `[b,c,a]` 融合后为 `[b,a,c]`
6. `hybridRetrieverFusesDenseAndSparse`：向量查询 `[1,0]` + 关键词 `KV Cache 缓存` 命中 `kv`

## 如何运行

由 `.github/workflows/ci-java.yml` 在 ubuntu-latest（Temurin 21）上执行：

```
mvn -B -f labs/java/01-vector-index/pom.xml test
```

## Java ↔ Rust ↔ Python 对照

| 概念 | Java | Rust | Python（本仓库） |
| --- | --- | --- | --- |
| top-k 结果 | `record Neighbor` | `struct Neighbor` | `dataclass SearchResult` |
| 排序比较器 | `Comparator.comparingDouble(...).reversed()` | `sort_by(cmp_neighbor)` | `sort(key=lambda r: (-r.score, r.doc_id))` |
| 聚类初始化 | `java.util.Random(seed)` | 自写 LCG | numpy `default_rng` |
| 错误处理 | 抛 `IllegalArgumentException` | `assert_eq!` panic | `raise ValueError` |

## 工业界对照

- **IVF**：Milvus / Faiss 的 `IVF_FLAT` 同款思路；生产会配合 PQ / SQ 量化压缩（IVF-PQ）
- **BM25 + 向量**：Qdrant / Elasticsearch 的 hybrid query，融合方法常用 RRF 或加权归一化
- **Rerank**：本仓库 Python 版展示了词项覆盖率 rerank，生产换 cross-encoder 模型
- Java 生态的可选项：Qdrant 官方 Java client、Elasticsearch Java client、LangChain4j、Spring AI
