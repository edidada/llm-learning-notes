# Rust · BPE 分词器 + 向量检索索引（Cargo workspace，零第三方依赖）

> 对应 `docs/02`（分词是模型第一层）与 `docs/03`（向量数据库检索）。
> 构建工具：Cargo（workspace 根 `labs/rust/Cargo.toml`）。测试由 `cargo test --workspace` 在 Actions 上执行。

## Crate 一：`bpe-tokenizer`（`01-bpe-tokenizer/`）

从零实现字节级 **BPE（Byte Pair Encoding）** 分词器 —— GPT 系列 / Llama / Qwen 分词器（tiktoken、SentencePiece、HuggingFace tokenizers）的核心算法。

### 算法三步

1. **初始化词表**：256 个基础字节 id（0..=255），任意 UTF-8 文本都能表示
2. **训练 merges**：统计语料里所有相邻 token 对的频次 → 合并最高频的一对为新 token → 词表 +1 → 重复直到达到 `vocab_size`（并列时按 pair 字典序取最小，保证确定性）
3. **编码**：把文本按空白预切分为块（空白附在后面的块上，GPT-2 风格）→ 每块字节序列按 merges 的顺序依次合并 → 得到 token id 序列；**解码**把 id 拼回字节再 `from_utf8_lossy`

### 关键 API

```rust
let tok = BpeTokenizer::train(corpus, 270);
let ids = tok.encode("low lower 你好");
assert_eq!(tok.decode(&ids), "low lower 你好");
```

### 测试（`src/lib.rs` 的 `mod tests`）

- ASCII + 中文往返 `decode(encode(x)) == x`
- 合并确实学会了：`"abababab"` 学 1 个 merge，`"abab"` 编成 2 个 token（id 256）
- 编码确定性；未见过的文本 + 空串往返；无空格文本往返

### 源码文件

- `src/lib.rs` —— 全部实现 + 单元测试
- `src/main.rs` —— 演示 bin `bpe-demo`（`cargo run -p bpe-tokenizer --bin bpe-demo`）

## Crate 二：`vector-search`（`02-vector-search/`）

从零实现 RAG 的检索引擎：**Flat（暴力精确）** 与 **IVF-Flat（倒排聚类，近似最近邻）**，余弦相似度。

### 核心结构

| 类型 | 作用 |
| --- | --- |
| `cosine(a, b)` | 余弦相似度（零向量返回 0） |
| `FlatIndex` | `add(id, &[f32])` / `search(query, k)` 全量精确排序 |
| `IvfFlatIndex::build(data, dim, nlist, iters, seed)` | k-means 聚类出 `nlist` 个质心（farthest-point 初始化 + Lloyd 迭代，自带确定性 LCG 随机数，无 rand crate） |
| `search(query, k, nprobe)` | 只扫描最近 `nprobe` 个簇的向量 |

### 测试验证的性质

- 余弦基础性质：同向 1、正交 0、反向 -1、零向量 0
- `FlatIndex` 返回 top-k 按分数降序、k 超过库大小不报错
- `IvfFlatIndex` 在 `nprobe == nlist` 时结果**等于** FlatIndex（完整扫描）
- `nprobe=1` 也能命中查询所在簇的 top-1
- 相同 seed 构建结果确定一致

### 源码文件

- `src/lib.rs` —— 实现 + 单测
- `src/main.rs` —— 演示 bin（`cargo run -p vector-search`）

## 如何运行

由 `.github/workflows/ci-rust.yml` 在 ubuntu-latest 上执行（stable 工具链）：

```
cargo test --workspace --manifest-path labs/rust/Cargo.toml
```

> 本地（Win11 / WSL）不编译，只在 Actions 上跑。

## 与 Java 的类比

- Rust `Vec<Vec<f32>>` ↔ Java `List<float[]>`；`Option` / `Result` ↔ `Optional` / 异常（但 Rust 强制处理错误）
- `assert_eq!` ↔ JUnit `assertEquals`；`#[cfg(test)] mod tests` ↔ 同文件内嵌测试类
- `impl` 块 + trait ↔ Java 类 + interface；所有权/借用在向量检索里体现为「`&[f32]` 借用、`to_vec()` 克隆」

## 工业界对照

- 分词：tiktoken（GPT 系）、SentencePiece（Llama 系）、Qwen 的 tiktoken 风格 BPE；生产版还有正则预切分、特殊 token、更精细的 token 数与压缩率评估
- 向量索引：Qdrant / Milvus 用 **HNSW**（图索引）或 IVF + PQ（乘积量化）；Qdrant 本身用 Rust 写；本 crate 的 IVF 是其最朴素的祖先
