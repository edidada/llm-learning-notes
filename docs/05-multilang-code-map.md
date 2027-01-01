# 05 · 多语言代码地图：从 0 到 1 的 LLM 工程实验

> 这一篇是 `labs/` 目录的「总目录 + 导览」：把 6 种语言（Python / C / C++ / Rust / Go / Java）的子项目，和 `docs/01`~`docs/04` 的知识体系一一对应起来；并说明每个实验的构建工具、CI 工作流、GPU 标记与学习顺序。

## 1. 为什么用多语言做同一套知识

一套 LLM 知识点，在不同语言里的形态完全不同：

| 语言 | 在这套体系里的角色 | 看问题的视角 |
| --- | --- | --- |
| **Java** | 你的主场（10 年经验） | 用熟悉语言建立直觉：集合、比较器、JUnit |
| **Python** | 算法与数据科学的默认语言 | 最短路径把公式变成可运行代码 |
| **C** | 数值内核的最底层表达 | 内存布局、位打包、量化误差界 |
| **C++** | 推理系统（llama.cpp / vLLM 内核）的语言 | RAII、模板、零开销抽象 |
| **Rust** | 新一代 AI 基础设施（Qdrant、candle 等）语言 | 所有权、无 GC、Cargo 工具链 |
| **Go** | 云原生服务与网关的语言 | goroutine、标准库 HTTP、极简并发模型 |
| GPU（Triton / CUDA） | 把 CPU 上想清楚的数学搬上 GPU | block/线程、共享内存、访存合并 |

## 2. 子项目总表

| # | 子目录 | 语言 | 构建工具 / 配置文件 | 演示的知识点 | 对应笔记 | CI workflow | GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `labs/python/01-micrograd` | Python | `pyproject.toml`（setuptools） | 自动微分引擎、反向传播、梯度下降、交叉熵梯度 | 01 §2-3 | `ci-python.yml` | 否 |
| 2 | `labs/python/02-tiny-gpt` | Python + NumPy | `pyproject.toml` | GPT 风格 Transformer：RMSNorm、RoPE、GQA、SwiGLU、因果掩码、**KV Cache**、温度/top-k/top-p 采样 | 01 §6-7、02 §B-C | `ci-python.yml` | 否 |
| 3 | `labs/python/03-rag-mini` | Python（零依赖） | `pyproject.toml` | 切块、哈希 Embedding、向量检索、BM25、混合融合、Rerank、带引用 Prompt | 03 | `ci-python.yml` | 否 |
| 4 | `labs/python/04-lora-dpo` | Python + NumPy | `pyproject.toml` | LoRA（冻结基座 + 低秩矩阵 + 合并）、DPO 损失与解析梯度、gradient check | 02 §A.3-4 | `ci-python.yml` | 否 |
| 5 | `labs/c/01-int8-quant` | C11 | `CMakeLists.txt` + CTest | 分组对称 INT8 / INT4 量化、int32 累加 matvec、误差界 | 02 §B | `ci-c.yml` | 否 |
| 6 | `labs/cpp/01-kv-cache-attention` | C++20 | `CMakeLists.txt` + FetchContent(GoogleTest) | KV Cache、decode attention、**online softmax**（FlashAttention 数学） | 02 §B | `ci-cpp.yml` | 否 |
| 7 | `labs/rust/01-bpe-tokenizer` | Rust | `Cargo.toml`（workspace） | 字节级 BPE 分词器：训练 merges、编码、解码 | 02 §A.1 | `ci-rust.yml` | 否 |
| 8 | `labs/rust/02-vector-search` | Rust | `Cargo.toml`（workspace） | 余弦相似度、Flat 精确检索、IVF-Flat（k-means + 倒排） | 03 | `ci-rust.yml` | 否 |
| 9 | `labs/go/01-inference-gateway` | Go 1.24 | `go.mod` | 连续批处理调度器、令牌桶限流、上下文窗口裁剪、HTTP/SSE 网关 | 02 §B-C | `ci-go.yml` | 否 |
| 10 | `labs/java/01-vector-index` | Java 21 | `pom.xml`（Maven + JUnit 5） | Flat / IVF 索引、BM25、RRF 融合、混合检索 | 03 | `ci-java.yml` | 否 |
| 11 | `labs/gpu/triton/01_fused_softmax.py` | Python + Triton | `requirements.txt` | 融合 softmax kernel、带宽测量 | 01 §6、02 §B | — | **是** |
| 12 | `labs/gpu/triton/02_flash_attention_lite.py` | Python + Triton | 同上 | Triton online-softmax 注意力前向 | 02 §B | — | **是** |
| 13 | `labs/gpu/triton/03_kv_cache_bench.py` | Python + PyTorch | 同上 | 有/无 KV Cache 的解码吞吐对比 | 02 §B | — | **是** |
| 14 | `labs/gpu/cuda/01_softmax.cu` | CUDA C++ | `nvcc` | 线程/共享内存/block 归约实现 softmax | 01 §6 | — | **是** |

> 标记 **是** 的 GPU 实验不进 Actions，运行方法见 `docs/09-gpu-labs.md`。

## 3. 知识点 ↔ 代码索引（倒排）

```
docs/01 地基
├── 监督学习 / 损失函数 / 梯度下降 / 反向传播 ── python/01-micrograd
├── 概率建模（softmax、温度、top-k、top-p） ── python/02-tiny-gpt/sampling.py
│                                          ── gpu/triton/01_fused_softmax.py
│                                          ── gpu/cuda/01_softmax.cu
└── 序列建模（自注意力、Transformer） ── python/02-tiny-gpt/model.py
                                     ── cpp/01-kv-cache-attention
                                     ── gpu/triton/02_flash_attention_lite.py

docs/02 现代大模型工程
├── 分词（BPE） ── rust/01-bpe-tokenizer
├── LoRA / DPO / RLHF 数学 ── python/04-lora-dpo
├── 量化（INT8 / INT4） ── c/01-int8-quant
├── KV Cache ── python/02-tiny-gpt（KVCache）
│            ── cpp/01-kv-cache-attention（KVCache 类 + attention_decode）
│            ── gpu/triton/03_kv_cache_bench.py
├── FlashAttention / online softmax ── cpp/01-kv-cache-attention（attention_flash）
│                                   ── gpu/triton/02_flash_attention_lite.py
├── 推理服务：连续批处理 / 限流 / 上下文窗口 / SSE ── go/01-inference-gateway
└── GPU 算子 ── gpu/triton/*、gpu/cuda/*

docs/03 RAG 与向量数据库
├── 切块 / Embedding / 混合检索 / Rerank / Prompt 拼接 ── python/03-rag-mini
├── 向量索引（Flat、IVF） ── rust/02-vector-search
│                        ── java/01-vector-index
└── BM25 / RRF / Hybrid ── java/01-vector-index
                        ── python/03-rag-mini
```

## 4. 推荐学习路线（按「10 年 Java + 有 C/C++ 基础」定制）

1. **热身（熟悉语言视角）**：`labs/java/01-vector-index/README.md` → 读 `IvfFlatIndex.java`、`Bm25Index.java`，跑一遍 JUnit 用例的断言逻辑；再看 `labs/rust/02-vector-search` 与 `labs/python/03-rag-mini` 做三方对照。
2. **从梯度下降走到 Transformer**：`labs/python/01-micrograd`（手写反向传播）→ `labs/python/02-tiny-gpt`（RoPE / GQA / KV Cache / 采样，重点看测试的等价性断言）。
3. **系统层视角**：`labs/c/01-int8-quant`（位打包、误差界）→ `labs/cpp/01-kv-cache-attention`（online softmax 与 KV Cache 的 C++ 实现）。
4. **工程化组件**：`labs/rust/01-bpe-tokenizer`（分词器）→ `labs/go/01-inference-gateway`（服务化：调度 / 限流 / 上下文窗口 / SSE）。
5. **对齐与微调**：`labs/python/04-lora-dpo`（LoRA + DPO 梯度推导）。
6. **上 GPU（可选，需申请 GPU）**：按 `docs/09-gpu-labs.md` 在 Kaggle / Colab / AutoDL 上跑 Triton 与 CUDA 实验，把数据回填到结果表。

## 5. 构建脚本全部在子文件夹

每个子项目的构建配置与代码同目录，仓库根没有全局构建文件：

| 子项目 | 构建脚本 | CI 里的构建/测试命令 |
| --- | --- | --- |
| python/01~04 | `pyproject.toml`（每个各一份） | `pip install -e "./labs/python/<lab>[test]"` → `pytest -q labs/python/<lab>/tests` → `python -m <module>` |
| c/01-int8-quant | `CMakeLists.txt` | `cmake -S ... -B build/c` → `cmake --build` → `ctest --test-dir build/c` |
| cpp/01-kv-cache-attention | `CMakeLists.txt`（FetchContent 拉 GoogleTest v1.15.2） | `cmake -S ... -B build/cpp` → `cmake --build` → `ctest --test-dir build/cpp` |
| rust/* | 根 `labs/rust/Cargo.toml`（workspace）+ 各 crate `Cargo.toml` | `cargo test --workspace --manifest-path labs/rust/Cargo.toml` |
| go/01-inference-gateway | `go.mod` | `go vet ./...` → `go test -v ./...` → `go build` |
| java/01-vector-index | `pom.xml` | `mvn -B -f labs/java/01-vector-index/pom.xml test` |

## 6. CI 与验证方式（只在 GitHub Actions 编译）

- 6 个 workflow：`ci-python.yml`、`ci-c.yml`、`ci-cpp.yml`、`ci-rust.yml`、`ci-go.yml`、`ci-java.yml`
- 触发条件：`push main` 下 `labs/<lang>/**` 变更（paths 过滤）+ `pull_request` + 手动 `workflow_dispatch`
- 权限最小化：`permissions: contents: read`
- **本地（Win11 / WSL）不编译、不运行**；所有编译、测试、Demo 输出都在 Actions 上完成

常用 `gh` 查看命令（在 Win11 的 PowerShell 里）：

```powershell
gh run list -R edidada/llm-learning-notes --limit 10
gh run watch <run-id> -R edidada/llm-learning-notes
gh run view <run-id> -R edidada/llm-learning-notes --log
gh run view <run-id> -R edidada/llm-learning-notes --log-failed
```

运行结论需归档到 `docs/github_action/`（后续按惯例补齐）。

## 7. 新增实验的约定

1. 目录：`labs/<language>/<NN>-<topic>/`，README、构建文件、源码、测试都放在该目录下
2. 每个实验必须有：`README.md`（定位 / 原理 / 运行 / 测试说明 / 工业界对照）+ 至少一个可断言的核心性质测试
3. 新增语言目录要新增对应 `.github/workflows/ci-<lang>.yml`（paths 过滤到 `labs/<lang>/**`）
4. GPU 实验放 `labs/gpu/`，README 顶部写 `[GPU]`，不进 CI；结果回填 `docs/09-gpu-labs.md`
5. 知识笔记角度：先给结论，再给公式/伪码，再给「与 Java / 生产组件的对应关系」
