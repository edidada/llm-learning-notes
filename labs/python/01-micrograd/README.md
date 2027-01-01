# Python 01 · micrograd：手写自动微分引擎

> 对应 `docs/01-llm-foundations.md` 第 3 节「梯度下降」：从 0 到 1 实现链式法则 + 反向传播。

## 目标

不依赖任何深度学习框架（只用标准库），用约 150 行实现：

- `Value`：标量节点，记录计算图上的前驱与局部梯度
- 四则运算 / `tanh` / `exp` / `log` 的前向与反向
- `backward()`：拓扑排序 + 反向传播，梯度累加到 `.grad`
- 三层小 MLP（`Neuron` → `Layer` → `MLP`），在 XOR 任务上用梯度下降收敛
- `cross_entropy`：大模型真正的训练损失（softmax + 负对数似然），验证其梯度等于 `softmax - onehot`

## 目录结构

```
01-micrograd/
├── pyproject.toml                  # 构建配置（setuptools），声明可选的 test 依赖
├── src/llmlab_micrograd/
│   ├── engine.py                   # Value / 自动微分（核心）
│   ├── nn.py                       # Neuron / Layer / MLP
│   ├── loss.py                     # MSE、交叉熵
│   └── __main__.py                 # 演示：XOR 训练收敛过程
└── tests/test_micrograd.py         # 数值梯度对齐、交叉熵梯度、XOR 收敛
```

## 核心原理

1. **计算图**：每一步运算生成新的 `Value`，保存 `_prev`（参与运算的两个节点）与 `_backward`（局部反向函数）。
2. **反向传播**：`backward()` 先对图做拓扑排序，再从输出节点倒序执行每个节点的 `_backward`，把梯度累加到上游。
3. **数值梯度对齐（gradient check）**：对复合表达式用中心差分
   \(\frac{f(x+\varepsilon)-f(x-\varepsilon)}{2\varepsilon}\)
   与解析梯度对比，误差应在 1e-4 以内 —— 这是验证反向传播写对没写对的通用方法。
4. **交叉熵梯度**：对 logits \(z\) 的梯度恰好是 \(\mathrm{softmax}(z) - \text{onehot}\)，测试逐元素断言验证。

## 与 Java 的类比

- `Value._backward` 就像链式调用里的回调钩子，只不过方向是从输出往回走。
- 计算图和反向传播 ≈ 把一次函数调用栈保留下来，依次回放并累加影响。

## 如何运行

本地不运行。推送到 GitHub 后由 `.github/workflows/ci-python.yml` 自动执行：

```
pip install -e ./labs/python/01-micrograd[test]
pytest -q labs/python/01-micrograd/tests
python -m llmlab_micrograd
```

查看日志：`gh run list --workflow ci-python.yml` / `gh run view <run-id> --log`。

## 测试覆盖的性质

| 测试 | 验证什么 |
| --- | --- |
| `test_simple_ops_and_gradients` | 乘法 + 加法链式法则的解析梯度 |
| `test_composite_expression_matches_numerical_gradient` | tanh / exp / log / 幂运算组合的梯度与数值差分一致 |
| `test_division_and_negation` | 除法和取负的梯度 |
| `test_cross_entropy_value_and_gradient` | 交叉熵值与 `softmax - onehot` 梯度 |
| `test_mlp_trains_on_xor` | 梯度下降真的能让非线性 MLP 学会 XOR |

## 工业界对照

生产训练不会手写标量 autograd，但这个引擎解释的正是 PyTorch `Tensor.backward()` 的全部机制：计算图 + 反向模式自动微分 + 梯度累加。工业界的差异只在规模（张量 GPU、混合精度、分布式）。
