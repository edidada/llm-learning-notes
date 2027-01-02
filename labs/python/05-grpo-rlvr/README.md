# python/05-grpo-rlvr · GRPO / RLVR 从零实现（2026 SOTA 后训练）

> 对应笔记：`docs/02` §A（后训练）、`docs/06-2026-sota-labs.md` §1
> 关键词：GRPO、RLVR、verifiable reward、group-relative advantage、PPO clip、k3 KL、DeepSeek-R1 / DAPO

## 1. 为什么 2026 年要学它

- 2024-12 DeepSeekMath 提出 **GRPO**：去掉 PPO 的 critic（价值网络），用「同一 prompt 采样的一组 G 条回答的组内均值」做 baseline，显存直接省掉一个与策略同规模的模型。
- 2025-01 DeepSeek-R1 把它和 **RLVR（可验证奖励强化学习）** 结合：数学题校验答案、代码跑单测、格式化检查，奖励来自**确定性校验器**而不是学出来的 reward model → 训练信号不被 reward hacking 污染。
- 2025-2026 工业界（DAPO、GSPO、R1 复现工作）都沿用同一骨架：**采样 G 条 → 组内归一化优势 → 带 clip 的重要性采样比率 → 对参考模型的 KL 惩罚**。本实验把这套骨架用 200 行 NumPy 写到能跑、能对梯度做数值检验。

## 2. 原理（公式）

对每个上下文（prompt）采样 $G$ 个回答，奖励 $r_i \in \{0,1\}$：

$$
A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r) + \varepsilon}
$$

组内奖励全相同（例如全对）时 $\operatorname{std}(r)=0$ → 优势置 0（没有学习信号）。这正好对应 2026 年"区分度消失 / advantage collapse"的讨论。

单样本损失（$r_i^{\text{ratio}} = \exp(\log \pi_\theta - \log \pi_{\theta_{old}})$）：

$$
\mathcal{L}_i = -\min\!\big(r_i^{\text{ratio}} A_i,\ \operatorname{clip}(r_i^{\text{ratio}}, 1-\epsilon, 1+\epsilon)\,A_i\big) + \beta\,\mathrm{KL}_{k3}(\pi_\theta \| \pi_{ref})
$$

- **k3 KL 估计器**（Schulman）：$u = \log \pi_{ref} - \log \pi_\theta$，$\mathrm{KL}_{k3} = e^{u} - u - 1 \ge 0$，小 $u$ 时 $\approx u^2/2$，方差比 $\log$-ratio 估计低。
- 梯度（对 logits 的解析式，见 `grpo.py`）：
  - $\frac{\partial \mathcal{L}_i}{\partial \log \pi_\theta} = -\frac{1}{G}\big[\mathbf{1}_{\text{未触发 clip}} \cdot r_i^{\text{ratio}} A_i + \beta(1 - e^{u})\big]$
  - 再乘以 softmax 雅可比：$\frac{\partial \log \pi(token)}{\partial z} = e_{token} - p$

## 3. 代码结构

```
05-grpo-rlvr/
├── pyproject.toml            # 包 llmlab-grpo → 模块 llmlab_grpo，依赖 numpy>=2
├── src/llmlab_grpo/
│   ├── env.py                # ModAddEnv：(a+b) mod digits，单 token 答案，奖励 = exact match
│   ├── grpo.py               # group_relative_advantage / k3_kl / grpo_context_loss_grad（含解析梯度）
│   ├── train.py              # train_grpo：组采样 → epochs 内层梯度步（让 ratio 偏离 1，clip 真正生效）
│   └── __main__.py           # demo：digits=10，300 步
└── tests/test_grpo.py        # 7 个断言测试
```

## 4. 测试断言（在 GitHub Actions `ci-python.yml` 中运行）

| 测试 | 断言的性质 |
| --- | --- |
| `test_group_relative_advantage_properties` | 非退化组均值 0 方差 1；全等组优势为 0；奖励高者优势更大 |
| `test_k3_kl_estimator` | 相同策略 KL=0；恒 ≥0；小 $u$ 时 $\approx u^2/2$；数值梯度 = $1-e^{u}$ |
| `test_softmax_and_log_softmax_consistency` | softmax 与 log_softmax 一致、行和为 1 |
| `test_loss_gradient_matches_finite_difference` | 解析梯度 = 有限差分（V=5, G=8, 含 clip 与 KL） |
| `test_clip_blocks_large_ratio_move` | ratio=1 不 clip 且把 token0 logit 推高；ratio=1.73>1.2 时 clip_frac=1、梯度为 0 |
| `test_training_improves_verifiable_reward` | digits=4：贪心准确率 0.25 → >0.85；clip 确实被触发；KL 偏离 0 |
| `test_entropy_shrinks_after_training` | 训练后策略熵 < 0.8·ln4（分布被锐化） |

> 注意：总损失在训练初期 ≈ 0（ratio=1 且 KL=0），随 KL 项增大而上升，**不能**断言 loss 下降。

## 5. 与生产 / Java 的对应

| 本实验 | 2026 生产组件 |
| --- | --- |
| `grpo_context_loss_grad` | TRL `GRPOTrainer`、verl、OpenRLHF 中的 `compute_loss`（同一条 PPO-clip + k3 KL 公式） |
| `ModAddEnv` 校验器 | 数学判题器（sympy）、代码沙箱单测、`math_verify` 等 verifiable reward |
| 组内归一化 | DAPO 的 token-level loss / 动态采样权重在此基础上再改 |
| `epochs` 内层循环 | GRPO 的 $\mu$（每个 batch 重复更新次数），让 ratio 离开 1 才能体现 clip 的作用 |
| Java 视角 | 可以把 logits 表看成 `double[contexts][vocab]`，梯度更新是 `logits[c] -= lr * grad / B` 的逐行数组运算 —— 和 SGD 更新权重矩阵没有本质区别 |

## 6. 运行

```bash
# GitHub Actions 中：pip install -e "./labs/python/05-grpo-rlvr[test]" → pytest → python -m llmlab_grpo
python -m llmlab_grpo
```

## 7. 参考文献

- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024), §4.1 GRPO
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (2025)
- Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (2025)
- Schulman, *Approximating KL Divergence* (blog, k3 estimator)
