# python/06-moe-routing · DeepSeekMoE 风格稀疏路由（2026 SOTA 架构）

> 对应笔记：`docs/02` §A（MoE）、`docs/06-2026-sota-labs.md` §2
> 关键词：Mixture-of-Experts、fine-grained experts、shared experts、node-limited routing、auxiliary-loss-free load balancing

## 1. 为什么 2026 年要学它

- 2025-2026 的旗舰开源模型（DeepSeek-V3/R1 671B-A37B、Qwen3-MoE、Llama 4、gpt-oss、Mixtral 系）几乎全是 **MoE**：每个 token 只激活 $k$ 个专家（如 8/256），总参数很大但单 token 计算量小。
- MoE 的三个工程难题在 DeepSeek-V3 报告里给出了 2026 年的标准答案：
  1. **细粒度专家 + 共享专家**：把专家切小、数量增多，并常驻若干共享专家吸收通用知识，提高参数效率；
  2. **node-limited（group-limited）routing**：先选 top-$k_g$ 组专家，再在组内选 top-$k$，限制跨节点 all-to-all 通信（EP 并行时）；
  3. **auxiliary-loss-free 负载均衡**：不用 aux loss（会损害性能），而是给每个专家一个 **bias $b_i$**，只参与路由选择、不进入门控权重，按负载符号更新。

## 2. 原理（公式）

**Top-k softmax 门控**（Mixtral / Qwen 风格，本实验 `topk_gate`）：

$$
p = \operatorname{softmax}(x W_g), \quad S = \operatorname{topk}(p, k), \quad w_j = \frac{p_j}{\sum_{i \in S} p_i}
$$

**DeepSeekMoE 前向**（`MoELayer`）：

$$
y = \sum_{s=1}^{N_s} \text{Expert}_s(x) + \sum_{i=1}^{k} w_i \cdot \text{Expert}_{e_i}(x), \quad \text{Expert}(x) = W_2\,\mathrm{SiLU}(W_1 x)
$$

**Group-limited routing**（`group_limited_topk`）：把 $E$ 个专家连续分成 $G$ 组，每组得分 $g_j = \max_{e \in \text{group } j} s_e$，保留 top-$k_g$ 组、把其余专家得分置 $-\infty$，再取 top-$k$。

**Auxiliary-loss-free bias 更新**（`BiasBalancer`）：选择时用 $s_e + b_e$，权重仍用原始 $s_e$；每步

$$
b_e \leftarrow b_e + \gamma \cdot \operatorname{sign}\!\big(\text{target} - \text{load}_e\big), \quad \text{target} = \frac{T \cdot k}{E}
$$

过载专家 bias 下降、欠载专家 bias 上升 → 负载自动趋平，不污染 loss。

## 3. 代码结构

```
06-moe-routing/
├── pyproject.toml              # 包 llmlab-moe → 模块 llmlab_moe
├── src/llmlab_moe/
│   ├── moe.py                  # softmax/silu, topk_gate, group_limited_topk, BiasBalancer, MoELayer
│   └── __main__.py             # demo：路由统计 + bias 均衡前后负载对比
└── tests/test_moe.py           # 6 个测试
```

## 4. 测试断言

| 测试 | 断言的性质 |
| --- | --- |
| `test_topk_gate_weights_and_order` | 权重行和为 1、按概率降序、并列取小专家号、等于选中项 softmax 再归一化 |
| `test_group_limited_topk_restricts_to_top_groups` | 只保留 top-$k_g$ 组的专家、返回的 mask 每组恰好被整组选中、选中项必在允许组内 |
| `test_group_limited_topk_validation` | $k_g \cdot (E/G) < k$、$E$ 不能被 $G$ 整除时报错 |
| `test_moe_forward_matches_manual_combination` | MoE 层输出 = 手写 Σ 权重×专家 + 共享专家（1e-12） |
| `test_bias_balancer_update_signs` | 过载减 $\gamma$、欠载加 $\gamma$、等于目标不变 |
| `test_bias_balancing_flattens_skewed_load` | 倾斜路由下 400 步 bias 更新后 max load 份额与 std 显著下降（均匀理想值 $k/E=0.25$） |
| `test_bias_only_changes_selection_not_gate_weights` | bias 只改选择（强制选专家 2），门控权重仍归一化为 1 |

## 5. 与生产 / Java 的对应

| 本实验 | 2026 生产组件 |
| --- | --- |
| `topk_gate` | Megatron-Core / vLLM `FusedMoE` 的 gate；生产用 grouped GEMM 批量算专家 |
| `group_limited_topk` | DeepSeek-V3 node-limited routing（EP 并行下限制跨机 token 数） |
| `BiasBalancer` | DeepSeek-V3 `e_score_correction_bias`（推理时也保留，但只用于选择） |
| `MoELayer` | vLLM `MixtralForCausalLM` / DeepSeek-V3 `DeepseekV3MoE` |
| Java 视角 | 每个专家就是一个 `(d_model → d_ff)` 的矩阵乘 + SiLU；路由是"按概率 top-k 的 switch"，像用 `PriorityQueue`/排序取前 k 个 key，再按专家分组做 batch 矩阵乘 |

## 6. 运行

```bash
python -m llmlab_moe
```

## 7. 参考文献

- Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer* (2017)
- Jiang et al., *Mixtral of Experts* (2024)
- DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024-12), §2.1.2 DeepSeekMoE：fine-grained + shared experts + aux-loss-free
- Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts* (2024)
