# Python 02 · tiny-gpt：纯 NumPy 的 GPT 风格 Transformer

> 对应 `docs/01-llm-foundations.md` 第 6-7 节（概率建模、序列建模）与 `docs/02-modern-llm-engineering.md` 的「KV Cache / 上下文窗口 / 长文本」。
> **纯推理演示**：权重随机，不训练；重点是现代 Transformer 的机制、形状与等价性验证。

## 覆盖的「2027 工业基线」组件

| 组件 | 实现位置 | 说明 |
| --- | --- | --- |
| RMSNorm + pre-norm 残差 | `rms_norm` / `Block` | Llama 系模型的标准归一化 |
| RoPE 旋转位置编码 | `apply_rope` | 让注意力天然携带相对位置信息，可外推 |
| 因果自注意力 | `CausalSelfAttention` | `key_pos > query_pos` 的位置 score 置 -inf |
| GQA 分组查询注意力 | `n_kv_head < n_head` | KV 头复用以省 KV Cache 显存 |
| SwiGLU 前馈层 | `MLP` | `W_down(silu(x W_gate) ⊙ (x W_up))` |
| KV Cache | `KVCache` | 增量解码每步只算 1 个 token |
| 温度 / top-k / top-p 采样 | `sampling.py` | 概率建模层的解码策略 |

## 目录结构

```
02-tiny-gpt/
├── pyproject.toml
├── src/llmlab_tinygpt/
│   ├── model.py        # GPTConfig / RMSNorm / RoPE / KV Cache / Attention / MLP / GPT
│   ├── sampling.py     # softmax(temperature, top_k, top_p) / generate
│   └── __main__.py     # 演示：full vs cached 最大误差 + 生成 token
└── tests/test_model.py
```

## 关键设计

### 1. 形状约定

- 输入 `idx`: `(T,)`；词嵌入 `wte[idx]`: `(T, d_model)`
- 注意力内部：`q: (T, n_head, head_dim)`，`k/v: (T, n_kv_head, head_dim)`
- GQA：`np.repeat(k, n_head // n_kv_head, axis=1)` 把 KV 头复用到与 Q 头对齐
- 权重矩阵行主序做 `x @ W`（等价于 PyTorch `linear` 的 `x @ W.T`，这里把 W 存成 `(in, out)` 省一次转置）

### 2. 因果掩码

```
mask = key_pos[None, :] > query_pos[:, None]     # (T, Tk)
scores = where(mask[None], -1e9, scores)         # 广播到所有 head
```

### 3. KV Cache 与两条等价性断言

- **full forward**：一次喂入 `T` 个 token 得到 `(T, V)` 的 logits
- **incremental**：逐个 token 喂入、每一步依赖 cache，得到 `(T, V)` 的 logits
- 测试要求两者 `allclose(atol=1e-4)`；也验证了「chunked prefill」（3+2+2 分块）等价。

这是 vLLM / SGLang 等推理引擎里「prefix cache 命中」的最朴素版本。

### 4. RoPE 的相对位置性质

`apply_rope` 第 `p` 个位置与第 `p+d` 个位置做点积，结果只与相对偏移 `d` 有关（与绝对位置 `p` 无关），测试用 `p=0/4/9` 三组采样验证。

### 5. 采样

`softmax(logits, temperature, top_k, top_p)` 返回概率向量，再 `rng.choice` 采样：

- `temperature → 0`：退化成 argmax（贪心）
- `top_k = 1`：等价贪心
- `top_p`：按概率降序取最小前缀集合，使累计概率 ≥ `top_p`

## 如何运行

由 `.github/workflows/ci-python.yml` 的 `02-tiny-gpt` matrix 任务自动执行：

```
pip install -e ./labs/python/02-tiny-gpt[test]
pytest -q labs/python/02-tiny-gpt/tests
python -m llmlab_tinygpt
```

## 工业界对照

- 真实模型把这里的 `np.float32` 矩阵乘换成 GPU 上的 CUDA/Triton kernel，把权重换成 BF16/FP8；
- KV Cache 在 vLLM 中用 PagedAttention 做分页管理；
- 权重不随机而是经过预训练 + SFT + RLHF 得到；
- 机制结构（RMSNorm、RoPE、GQA、SwiGLU、因果掩码）与 Llama 3 / Qwen 3 等主流通用基座同构。
