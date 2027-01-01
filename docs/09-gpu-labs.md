# 09 · GPU 实验（单独标记 · 不在 CI 运行）

> 本仓库里凡涉及 GPU 的代码统一放在 `labs/gpu/`，并在各处用 **`[GPU]`** 标记。
> 它们 **不在 GitHub Actions 上编译/运行**（runner 无 GPU、无 CUDA）。由你申请 GPU 后手动跑，把数据回填到本文末尾的结果表。

## 1. 为什么 GPU 实验要单独标记

- 本地 Win11 / WSL **不编译**是既定约定；Actions 的 ubuntu-latest runner 也没有 GPU，无法验证 CUDA/Triton 代码
- GPU 代码依赖：NVIDIA 驱动 + CUDA 12.x + PyTorch 2.x（自带 Triton）
- 需要真实 GPU 才能测出有意义的数据：kernel 耗时、有效带宽、显存峰值、tokens/s

## 2. 可用平台（按获取难易排序）

| 平台 | 典型 GPU | 获取方式 | 适合跑什么 |
| --- | --- | --- | --- |
| **Kaggle Notebooks** | T4 x2 / P100（每周免费额度） | 新建 notebook → Settings → Accelerator 选 GPU | Triton 脚本、PyTorch 基准 |
| **Google Colab** | 免费 T4；Pro 有 L4 / A100 | Runtime → Change runtime type → GPU | Triton 脚本、`nvcc` 编译 CUDA |
| **AutoDL** | 按小时租：RTX 4090 / 5090 / L40S / A100 等 | 选自带 PyTorch 2.x + CUDA 12.x 的镜像，SSH/JupyterLab | 需要固定机型或更长时间跑的对比实验 |

> 三者都只需要能 `import torch; torch.cuda.is_available() == True`。GPU 型号/可用性以平台当日为准。

## 3. 实验清单

### 3.1 `labs/gpu/triton/01_fused_softmax.py` —— Triton 融合 softmax

- 对应：`docs/01` §6 softmax、`docs/02` §B kernel fusion
- 做什么：对 `(14584, 781)` fp16 矩阵按行做 softmax，一个 program 处理一行，`BLOCK_SIZE = next_power_of_2(n_cols)`；对比 `torch.softmax`
- 验证：`max_abs_err`（fp16 期望 < 5e-3）；`triton.testing.do_bench` 测耗时并换算有效带宽（读+写字节 / 时间）
- 运行：`python labs/gpu/triton/01_fused_softmax.py`
- 记录：`max_abs_err`、`triton_ms`、`torch_ms`、GB/s

### 3.2 `labs/gpu/triton/02_flash_attention_lite.py` —— Triton online-softmax 注意力

- 对应：`docs/02` §B FlashAttention；`labs/cpp/01` 的 CPU 版数学原型
- 做什么：形状 `(B=2, H=4, N=128, D=64)` fp16，非因果；每个 program 负责 `(batch*head, query 行)`，沿 key 维按 `BLOCK_N` 分块做 online softmax（`m` / `l` / `acc`），**不物化 N×N 分数矩阵**
- 验证：与 PyTorch 参考实现（`softmax(q kᵀ/√d) v`，fp32 计算）比 `max_abs_err`（fp16 期望 < 2e-2）
- 运行：`python labs/gpu/triton/02_flash_attention_lite.py`
- 记录：`max_abs_err`、`BLOCK_N=32/64/128` 各自的 ms

### 3.3 `labs/gpu/triton/03_kv_cache_bench.py` —— KV Cache 吞吐对比（PyTorch）

- 对应：`docs/02` §B KV Cache
- 做什么：4 层、8 头、d_model=512、fp16 的玩具注意力解码循环，前缀 512 token，生成 64 步；`use_cache=True` 前缀 K/V 只投影一次并逐步追加，`use_cache=False` 每步重算整个前缀
- 输出：两种模式的 tokens/s 与显存峰值
- 运行：`python labs/gpu/triton/03_kv_cache_bench.py`
- 记录：`with_kv_cache` 与 `without_kv_cache` 各自 tok/s、peak_mem MB、加速比

### 3.4 `labs/gpu/cuda/01_softmax.cu` —— CUDA C++ row-wise softmax

- 对应：`docs/01` §6 softmax；对比 Triton 写法（见 `labs/gpu/cuda/README.md`）
- 做什么：64 行 × 1024 列，每行一个 block（256 线程），shared memory 两次树形归约（max、sum），再归一化；校验每行和 ≈ 1；CUDA event 计时 50 次取平均
- 编译运行（Colab / AutoDL / 带 nvcc 的 Kaggle）：
  ```
  nvcc -O2 -o softmax labs/gpu/cuda/01_softmax.cu
  ./softmax
  ```
- 记录：`sum_check_bad`（应为 0）、`avg_ms`

## 4. 结果记录表（你来填）

> 跑完后把输出贴到这里；格式：平台/GPU 型号、关键数值。

| 日期 | 脚本 | 平台 / GPU | 关键结果 | 备注 |
| --- | --- | --- | --- | --- |
| 待填 | 01_fused_softmax.py | — | max_abs_err=?, triton_ms=?, torch_ms=? | |
| 待填 | 02_flash_attention_lite.py | — | max_abs_err=?, block32/64/128_ms=? | |
| 待填 | 03_kv_cache_bench.py | — | cache_tok/s=?, no_cache_tok/s=?, 加速比=? | |
| 待填 | cuda/01_softmax.cu | — | sum_check_bad=?, avg_ms=? | |

## 5. 常见问题

| 现象 | 处理 |
| --- | --- |
| `CUDA is not available` | 平台没开 GPU 运行时（Kaggle Settings 选 GPU / Colab 改运行时类型） |
| `import triton` 失败 | `pip install -U triton`（多数镜像已随 PyTorch 2.x 自带） |
| Triton 编译报错带版本号 | 对比 PyTorch 与 Triton 版本匹配；可 `pip install -U torch triton` |
| `nvcc: command not found` | Colab 通常自带；没有就用 Triton 版脚本，或在 AutoDL 选 CUDA 镜像 |
| 结果波动大 | 先 warm-up 若干次再计时（脚本里的 `do_bench` 已处理）；记录 GPU 型号 |
