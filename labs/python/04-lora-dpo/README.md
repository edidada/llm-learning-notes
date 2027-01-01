# Python 04 · lora-dpo：LoRA 适配器与 DPO 偏好对齐

> 对应 `docs/02-modern-llm-engineering.md` §A.3（RLHF / DPO）与 §A.4（LoRA）。

## 目标

用 NumPy 从零实现两件现代大模型工程的核心技术：

1. **LoRA**：冻结基座权重 `W`，只训练低秩矩阵 `A`、`B`，验证三件事：
   - 初始化时 `B = 0`，适配器是「零扰动」
   - 推理时可以把 `B·A` 合并回 `W`，得到 `W_eff = W + (α/r)·B A`，无额外推理开销
   - 可训练参数占比（例如 1024×1024 线性层 r=8 时 < 2%）
2. **DPO**：实现损失与解析梯度，并用数值差分做 gradient check

```
margin = β · [(log π(y_w) − log π_ref(y_w)) − (log π(y_l) − log π_ref(y_l))]
loss   = −log σ(margin) = softplus(−margin)
```

其中 `y_w` 是 chosen（偏好回答）、`y_l` 是 rejected（较差回答）、`π_ref` 是冻结的参考模型。

## 目录结构

```
04-lora-dpo/
├── pyproject.toml
├── src/llmlab_loradpo/
│   ├── lora.py      # LoRALinear
│   ├── dpo.py       # sigmoid / log_softmax / dpo_pair_loss / dpo_grad_logits
│   ├── train.py     # 玩具分类策略上的全批量 DPO 梯度下降
│   └── __main__.py  # 演示：LoRA 参数占比 + DPO loss/margin 变化
└── tests/test_lora_dpo.py
```

## 关键推导（Java 同学也能一眼看懂的版本）

- 策略是词表上的 categorical 分布：`p = softmax(θ)`，`log π(token) = log_softmax(θ)[token]`
- 对 `θ` 求导时，`log_softmax` 的雅可比是 `(onehot − p)`；由于 chosen 与 rejected 各贡献一项、且方向相反，`p` 项恰好抵消：

$$\frac{\partial L}{\partial \theta} = -\sigma(-\text{margin}) \cdot \beta \cdot (\text{onehot}_w - \text{onehot}_l)$$

- 测试用中心差分验证这个简化结果与数值梯度一致（atol 1e-5）。

## 测试验证的性质

| 测试 | 验证什么 |
| --- | --- |
| `test_lora_is_noop_at_init_and_matches_merged_after_update` | B=0 时无扰动；更新后 forward == merged weight forward |
| `test_lora_trainable_param_count_is_small` | 参数量 = 2·r·d，占比 < 2% |
| `test_log_softmax_and_pair_loss` | margin=0 时 loss=log2；偏好更优时 loss 下降 |
| `test_dpo_gradient_matches_numeric_gradient` | 解析梯度 == 中心差分数值梯度 |
| `test_dpo_training_increases_preferred_probability` | 300 步 DPO 后 loss 下降、平均 margin > 0 |

## 如何运行

由 `.github/workflows/ci-python.yml` 的 `04-lora-dpo` matrix 任务执行：

```
pip install -e ./labs/python/04-lora-dpo[test]
pytest -q labs/python/04-lora-dpo/tests
python -m llmlab_loradpo
```

## 工业界对照

- LoRA 是 Hugging Face PEFT 的默认微调方式；消费级显卡上做 QLoRA（4bit 量化基座 + LoRA）即可微调 7B~70B 模型；
- DPO 已取代 RLHF（PPO）成为开源模型对齐的主流（Llama 3、Qwen 3 的后训练都包含 DPO 或其变体）；更进一步的变体有 IPO、KTO、ORPO、GRPO 等；
- 本例把「策略」从大模型简化为 4 个 token 的 logits 向量，但梯度表达式与真实 DPO 完全同构。
