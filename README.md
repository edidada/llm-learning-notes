# LLM Learning Notes

面向有经验工程背景（Java 10 年 + C/C++ 基础）的大模型（LLM）新手学习笔记 + 多语言从 0 到 1 代码实验：从经典机器学习地基，到现代大模型工程，再到 RAG、向量数据库与云基础设施。

- 文档：`docs/` —— 先讲清「为什么」，公式 + 类比（Java / Android 视角）+ 可验证结论
- 代码：`labs/` —— 6 种语言（Python、C、C++、Rust、Go、Java）独立子项目，构建脚本都在子文件夹
- CI：`.github/workflows/` —— 6 个 GitHub Actions 工作流，**只在 Actions 上编译与测试**（本地 Win11 / WSL 不编译）
- GPU：`labs/gpu/` —— 标 `[GPU]` 的实验不进 CI，由你在 Kaggle / Colab / AutoDL 上手动跑（见 `docs/09-gpu-labs.md`）

## 目录

| 文档 | 主题 | 关键词 |
| --- | --- | --- |
| [docs/01-llm-foundations.md](docs/01-llm-foundations.md) | 大模型的底层：经典机器学习地基 | 监督学习、损失函数、梯度下降、泛化、正则化、概率建模、序列建模 |
| [docs/02-modern-llm-engineering.md](docs/02-modern-llm-engineering.md) | 现代大模型工程 | 预训练、指令微调、RLHF、DPO、LoRA、MoE、推理优化、上下文窗口、长文本、Agent |
| [docs/03-rag-and-vector-database.md](docs/03-rag-and-vector-database.md) | RAG 与向量数据库 | RAG、Embedding、Chunk、HNSW、Rerank、Qdrant |
| [docs/04-adjacent-engineering-notes.md](docs/04-adjacent-engineering-notes.md) | 相邻工程知识点（Inbox） | ECS、Android Common Kernel、内存抖动实验、OpenCode 语音 bug |
| [docs/05-multilang-code-map.md](docs/05-multilang-code-map.md) | **多语言代码地图（总导览）** | 子项目总表、知识点 ↔ 代码索引、学习路线、CI 说明 |
| [docs/09-gpu-labs.md](docs/09-gpu-labs.md) | **GPU 实验（单独标记）** | Triton、CUDA、KV Cache 基准、Kaggle / Colab / AutoDL 运行指引 |

## 代码总表（labs/）

| 子项目 | 语言 | 知识点 | CI |
| --- | --- | --- | --- |
| `labs/python/01-micrograd` | Python | 手写自动微分 / 反向传播 / 梯度下降 / 交叉熵 | `ci-python.yml` |
| `labs/python/02-tiny-gpt` | Python + NumPy | GPT 风格 Transformer：RMSNorm、RoPE、GQA、SwiGLU、KV Cache、采样 | `ci-python.yml` |
| `labs/python/03-rag-mini` | Python | RAG 全链路：chunk、embedding、向量/BM25/混合检索、rerank、prompt | `ci-python.yml` |
| `labs/python/04-lora-dpo` | Python + NumPy | LoRA 低秩适配、DPO 损失与解析梯度（gradient check） | `ci-python.yml` |
| `labs/c/01-int8-quant` | C11 | 分组 INT8 / INT4 量化、int32 累积 matvec、误差界 | `ci-c.yml` |
| `labs/cpp/01-kv-cache-attention` | C++20 | KV Cache、decode attention、online softmax（FlashAttention 数学） | `ci-cpp.yml` |
| `labs/rust/01-bpe-tokenizer` | Rust | 字节级 BPE 分词器（训练、编码、解码） | `ci-rust.yml` |
| `labs/rust/02-vector-search` | Rust | Flat / IVF-Flat 向量索引 | `ci-rust.yml` |
| `labs/go/01-inference-gateway` | Go | 连续批处理调度、令牌桶限流、上下文窗口、HTTP + SSE 网关 | `ci-go.yml` |
| `labs/java/01-vector-index` | Java 21 | Flat / IVF、BM25、RRF、混合检索（Maven + JUnit 5） | `ci-java.yml` |
| `labs/gpu/...` **[GPU]** | Python + Triton / CUDA | 融合 softmax、Triton attention、KV Cache 基准、CUDA softmax | 不进 CI |

## CI 状态

[![ci-python](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-python.yml/badge.svg)](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-python.yml)
[![ci-c](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-c.yml/badge.svg)](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-c.yml)
[![ci-cpp](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-cpp.yml/badge.svg)](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-cpp.yml)
[![ci-rust](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-rust.yml/badge.svg)](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-rust.yml)
[![ci-go](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-go.yml/badge.svg)](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-go.yml)
[![ci-java](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-java.yml/badge.svg)](https://github.com/edidada/llm-learning-notes/actions/workflows/ci-java.yml)

## 知识地图

```
数据 → 预训练（监督学习 / 损失函数 / 梯度下降
              → 泛化 / 正则化 / 概率建模 / 序列建模）
     → SFT 指令微调
     → RLHF / DPO 对齐
     → 推理优化（KV Cache / 量化 / PagedAttention / 投机解码）→ 部署上线
     → 应用（上下文窗口 / 长文本 / RAG / Agent）
```

- 前半段（预训练 → SFT → RLHF）回答"模型是怎么造出来的"（→ `docs/01`、`docs/02`、`labs/python/01`、`labs/python/04`、`labs/rust/01`）
- 中间（推理优化）回答"模型怎么又快又省地跑起来"（→ `labs/python/02`、`labs/c/01`、`labs/cpp/01`、`labs/go/01`、`labs/gpu/*`）
- 后半段（上下文窗口 / 长文本 / RAG / Agent）回答"模型怎么被用起来"（→ `docs/03`、`labs/python/03`、`labs/rust/02`、`labs/java/01`）

## 仓库结构

```
llm-learning-notes/
├── README.md
├── docs/                    # 学习笔记（01-04 笔记、05 代码地图、09 GPU 实验）
├── labs/                    # 多语言代码（代码 + 构建脚本 + README + 测试都在子文件夹）
│   ├── python/01-micrograd 02-tiny-gpt 03-rag-mini 04-lora-dpo
│   ├── c/01-int8-quant
│   ├── cpp/01-kv-cache-attention
│   ├── rust/01-bpe-tokenizer 02-vector-search
│   ├── go/01-inference-gateway
│   ├── java/01-vector-index
│   └── gpu/                 # [GPU] Triton / CUDA，不进 CI
└── .github/workflows/       # ci-python / ci-c / ci-cpp / ci-rust / ci-go / ci-java
```

## 仓库规划（Roadmap）

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 阶段一 | Markdown 学习笔记（`docs/01`~`04`、`05`、`09`） | 已完成 |
| 阶段二 | 多语言示例代码 + 子目录构建工具（Python / C / C++ / Rust / Go / Java） | 已完成 |
| 阶段三 | GitHub Actions 工作流：编译、测试、Demo 输出 | 已完成（6 条 workflow） |
| 阶段四 | GPU 实验数据回填（`docs/09-gpu-labs.md` 结果表） | 已完成：Colab T4 实测全部通过（2027-01-02）；Kaggle T4 队列等待中 |

## 开发约定

- 本地（Win11 / WSL）**不编译、不运行代码**；编译与测试统一由 GitHub Actions 完成。
- 通过 `gh run list` / `gh run view --log` 查看 Actions 运行日志，结论归档到 `docs/github_action/`。
- 文档命名：`docs/NN-topic-name.md`（小写、连字符、两位序号前缀）；子项目命名：`labs/<language>/<NN>-<topic>/`。
- 每个子项目自带构建配置（`pyproject.toml` / `CMakeLists.txt` / `Cargo.toml` / `go.mod` / `pom.xml`）+ `README.md` + 测试。
- GPU 相关代码放 `labs/gpu/` 并在 README / 文档中标 `[GPU]`，不进 CI。
- 笔记原则：先给结论，再给类比（Java / Android 视角），最后给可验证的关键点。

## 参考文献

- Vaswani et al., *Attention Is All You Need* (2017)
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020)
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021)
- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT, 2022)
- Rafailov et al., *Direct Preference Optimization* (DPO, 2023)
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, 2023)
- Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023)
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022)
