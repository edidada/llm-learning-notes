# [GPU] CUDA 01 · row-wise softmax kernel

> **GPU 专用，不进 CI**。请在 Colab / AutoDL / Kaggle 带 GPU 的机器上手动编译运行。

## 构建运行

```bash
nvcc -O2 -o softmax 01_softmax.cu
./softmax
```

预期输出类似：

```
[cuda-softmax] rows=64 cols=1024 sum_check_bad=0 avg_ms=0.0xxx
```

## 核心思路

- 一个 block 处理一行（`blockIdx.x = row`），block 内 256 线程跨步遍历列
- 行内 max → 行内 exp 求和 → 归一化，两次 block 级归约（shared memory `buf[]` + `__syncthreads()` 树形归约）
- 减去 `row_max` 保证数值稳定（与 `docs/01` 的 softmax 公式一致）
- 结束时验证每行和 ≈ 1（`sum_check_bad == 0`）

## 与 Triton 版对照

| | CUDA C++ | Triton Python |
| --- | --- | --- |
| 抽象层级 | 线程/共享内存手工管理 | 以 block 程序为单位写「块级」代码 |
| 代码量 | ~100 行 | ~40 行 |
| 调试难度 | 高（越界/竞争/同步） | 中 |
| 性能上限控制 | 最细 | 编译器自动调优（num_warps/num_stages） |

2017-2022 年写 GPU kernel 几乎全是 CUDA C++；2024 起 Triton 成为大模型算子（尤其注意力、MoE）的主流写法之一，两者并存。
