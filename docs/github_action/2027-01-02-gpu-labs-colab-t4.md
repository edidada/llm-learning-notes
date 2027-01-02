# GPU 实测记录 · 2027-01-02 · labs/gpu（Colab T4 one-shot）

> 触发：`colab run --gpu T4 --timeout 600 -s llm-learning-gpu labs/gpu/colab/run_colab_oneshot.py`（在 WSL Ubuntu 执行，Colab CLI 一次会话跑完自动释放）
> 被测代码：仓库 `edidada/llm-learning-notes` main `a079ae6`（VM 上 `git clone` 得到，`labs/gpu/` 与本地一致）
> 结果：4 个 GPU 实验 **全部通过**；本次只做了「验证 + 测数」，本地 Win11 / WSL 未编译任何代码

## 环境

| 项 | 值 |
| --- | --- |
| 平台 / GPU | Google Colab 一次性会话，**Tesla T4**，compute capability 7.5，显存 15360 MiB，驱动 580.82.07 |
| Python 栈 | torch 2.14.1+cu130（CUDA 13.0），Triton 3.8.0 |
| CUDA 编译器 | nvcc 13.0.88（V13.0.88） |
| 会话回收 | 跑完自动 `Stop`，`colab sessions` → No active sessions，`colab usage` → Usage rate 0.00/hr，Active assignments 0 |

## 结果

| 脚本 | rc | 关键数值 | 说明 |
| --- | --- | --- | --- |
| `triton/01_fused_softmax.py` | 0 | `max_abs_err=1.526e-05`；Triton **0.2340 ms（194.7 GB/s）** vs `torch.softmax` 0.3138 ms | shape (14584, 781) fp16；融合 kernel 比 PyTorch 快约 **1.34×**；读写 45.56 MB / 0.234 ms ≈ 194.7 GB/s（T4 理论 ~320 GB/s，约 61%） |
| `triton/02_flash_attention_lite.py` | 0 | `max_abs_err=1.221e-04`；BLOCK_N=32: 0.1473 ms / 64: 0.0975 ms / 128: 0.0532 ms | B=2,H=4,N=128,D=64 fp16；N=128 时 BLOCK_N=128 表示一次装完、不循环，所以最快（教学形状小，数字只作趋势参考） |
| `triton/03_kv_cache_bench.py` | 0 | 有 cache **640.09 tok/s**（peak 23.8 MB）vs 无 cache 240.11 tok/s（peak 19.6 MB） | KV Cache 提速 **2.67×**；显存多 ~4.2 MB（4 层 × 2(K,V) × (512+64) × 512 × 2 B ≈ 4.7 MB 理论值，量级吻合） |
| `cuda/01_softmax.cu` | 0 | `sum_check_bad=0`，`avg_ms=0.0119` | 64×1024 fp32，nvcc `-O2` 编译成功；每行和与 1 的偏差 < 1e-4；50 次平均 11.9 µs（约 44 GB/s，形状太小以 launch 开销为主） |

## 原始输出（colab run 日志）

```text
[colab] Creating session 'llm-learning-gpu'...
[colab] Session READY (llm-learning-gpu). Executing labs/gpu/colab/run_colab_oneshot.py...

$ nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
Tesla T4, 7.5, 15360 MiB, 580.82.07
[exit 0]

$ python3 -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available(), 'triton', triton.__version__)"
torch 2.14.1+cu130 cuda 13.0 avail True triton 3.8.0
[exit 0]

$ nvcc --version | tail -2 || true
Cuda compilation tools, release 13.0, V13.0.88
Build cuda_13.0.r13.0/compiler.36424714_0
[exit 0]

$ git clone -q --branch main https://github.com/edidada/llm-learning-notes.git /content/llm-learning-notes
[exit 0]

$ git -C /content/llm-learning-notes log --oneline -1
a079ae6 feat(gpu): add Kaggle kernel harness to run labs/gpu on free T4 GPU
[exit 0]

$ cd /content/llm-learning-notes/labs/gpu/triton && python3 -u 01_fused_softmax.py
[gpu-softmax] shape=(14584, 781) max_abs_err=1.526e-05
[gpu-softmax] triton: 0.2340 ms  (194.7 GB/s)
[gpu-softmax] torch : 0.3138 ms
[exit 0]

$ cd /content/llm-learning-notes/labs/gpu/triton && python3 -u 02_flash_attention_lite.py
[gpu-attention] B=2 H=4 N=128 D=64 dtype=fp16 max_abs_err=1.221e-04
[gpu-attention] BLOCK_N=32: 0.1473 ms
[gpu-attention] BLOCK_N=64: 0.0975 ms
[gpu-attention] BLOCK_N=128: 0.0532 ms
[exit 0]

$ cd /content/llm-learning-notes/labs/gpu/triton && python3 -u 03_kv_cache_bench.py
[gpu-kv-cache] without_kv_cache:   240.11 tok/s  peak_mem=   19.6 MB
[gpu-kv-cache] with_kv_cache   :   640.09 tok/s  peak_mem=   23.8 MB
[exit 0]

$ nvcc -O2 -o /content/cuda_01_softmax /content/llm-learning-notes/labs/gpu/cuda/01_softmax.cu
[exit 0]

$ /content/cuda_01_softmax
[cuda-softmax] rows=64 cols=1024 sum_check_bad=0 avg_ms=0.0119
[exit 0]

===== SUMMARY =====
- 01_fused_softmax.py: OK
- 02_flash_attention_lite.py: OK
- 03_kv_cache_bench.py: OK
- nvcc compile: OK
- cuda run: OK
[colab] Stopping session 'llm-learning-gpu'...
[colab] Session terminated.
```

## 这次怎么跑的（可复用步骤）

1. 看 `labs/gpu/README.md` 与 `labs/gpu/colab/run_colab_oneshot.py`；脚本逻辑 = 打印环境 → `git clone` 公开仓库 main → 依次跑 3 个 Triton 脚本 → `nvcc -O2` 编译并运行 `cuda/01_softmax.cu`。子进程输出用 `PIPE` 逐行 `print(flush=True)` 回传（Colab 内核只回传本进程 stdout，30 s 无输出会被 CLI 判超时）。
2. 在 WSL 里（Colab CLI 已登录、凭据在 `~/.config/colab-*`）：
   ```bash
   cd /mnt/d/develops/git/github/LLM/llm-learning-notes
   colab run --gpu T4 --timeout 600 -s llm-learning-gpu labs/gpu/colab/run_colab_oneshot.py
   colab sessions   # 应为 No active sessions
   colab usage      # Usage rate 应为 0.00/hr
   ```
3. 注意：脚本里 clone 的是 **已 push 的 main**，本地改了 `labs/gpu/` 要先 push 再跑 colab。

## 关于 Kaggle 通道（同日尝试）

- 按 `D:\develops\git\github\kaggle_scripts\README.md` 确认：kaggle CLI 2.2.6 装在 **WSL Ubuntu**（`~/.local/bin/kaggle`），凭据为新版 `~/.kaggle/access_token`（`chmod 600`）；`kaggle config view` 显示 `username: wdidada`，`kaggle competitions list` 正常返回 → 凭据可用。
- 已创建私有 Dataset `wdidada/llm-learning-notes-gpu-labs`（`labs/gpu/` 快照，含 `triton/`、`cuda/`）并 `kaggle kernels push -p labs/gpu/kaggle --accelerator NvidiaTeslaT4` 推送脚本 kernel `wdidada/llm-learning-notes-gpu-run`（`enable_internet: false`，只用挂载的 dataset）。
- 推送成功后约 20 分钟一直处于 `KernelWorkerStatus.QUEUED`（免费 T4 队列；与之前 llm_infra_my 的经验一致）。因此先用 Colab T4 拿到数据；Kaggle 那次如果后续跑完，可用下面的命令取回 `gpu_lab_results.md` 作为第二组数据补充：
  ```bash
  kaggle kernels status wdidada/llm-learning-notes-gpu-run
  kaggle kernels output wdidada/llm-learning-notes-gpu-run -p /tmp/kgl/out -o
  ```
- 复现脚本与说明见 `labs/gpu/kaggle/README.md`。
