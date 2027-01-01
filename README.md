# LLM Learning Notes

面向新手的大模型（LLM）学习笔记：从经典机器学习地基，到现代大模型工程，再到 RAG、向量数据库与云基础设施。

## 目录

| 文档 | 主题 | 关键词 |
| --- | --- | --- |
| [docs/01-llm-foundations.md](docs/01-llm-foundations.md) | 大模型的底层：经典机器学习地基 | 监督学习、损失函数、梯度下降、泛化、正则化、概率建模、序列建模 |
| [docs/02-modern-llm-engineering.md](docs/02-modern-llm-engineering.md) | 现代大模型工程 | 预训练、指令微调、RLHF、DPO、LoRA、MoE、推理优化、上下文窗口、长文本、Agent |
| [docs/03-rag-and-vector-database.md](docs/03-rag-and-vector-database.md) | RAG 与向量数据库 | RAG、Embedding、Chunk、HNSW、Rerank、Qdrant |
| [docs/04-adjacent-engineering-notes.md](docs/04-adjacent-engineering-notes.md) | 相邻工程知识点（Inbox） | ECS、Android Common Kernel、内存抖动实验、OpenCode 语音 bug |

## 知识地图

```
数据 → 预训练（监督学习 / 损失函数 / 梯度下降
              → 泛化 / 正则化 / 概率建模 / 序列建模）
     → SFT 指令微调
     → RLHF / DPO 对齐
     → 推理优化（KV Cache / 量化 / PagedAttention / 投机解码）→ 部署上线
     → 应用（上下文窗口 / 长文本 / RAG / Agent）
```

- 前半段（预训练 → SFT → RLHF）回答"模型是怎么造出来的"。
- 中间（推理优化）回答"模型怎么又快又省地跑起来"。
- 后半段（上下文窗口 / 长文本 / RAG / Agent）回答"模型怎么被用起来"。

## 仓库规划（Roadmap）

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 阶段一 | Markdown 学习笔记（当前目录 `docs/`） | 已完成（首次提交） |
| 阶段二 | 多语言示例代码 + 构建工具配置（Python / C++ / Rust 等） | 规划中 |
| 阶段三 | GitHub Actions 工作流：编译、测试、调试 | 规划中 |

阶段二的预留结构（规划，尚未创建）：

```
code/<language>/<topic>/    # 每个示例自带构建配置，如 pyproject.toml / CMakeLists.txt / Cargo.toml
.github/workflows/<topic>.yml
docs/github_action/         # Actions 运行日志与结论归档
```

## 开发约定

- 本地（Win11 / WSL）**不编译、不运行代码**；编译与测试统一由 GitHub Actions 完成。
- 通过 `gh run list` / `gh run view --log` 查看 Actions 运行日志，结论归档到 `docs/github_action/`。
- 文档命名：`docs/NN-topic-name.md`（小写、连字符、两位序号前缀）。
- 笔记原则：先给结论，再给类比（以 Android 开发作类比），最后给可验证的关键点。

## 参考文献

- Vaswani et al., *Attention Is All You Need* (2017)
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020)
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021)
- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT, 2022)
- Rafailov et al., *Direct Preference Optimization* (DPO, 2023)
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM, 2023)
- Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* (2023)
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022)
