# [GPU] labs/gpu · 需要 NVIDIA GPU 的独立实验（不进 CI）

> 本目录所有脚本 **不在 GitHub Actions 里运行**（runner 没有 GPU，也不安装 CUDA/Triton）。
> 由你 在 **Kaggle Notebooks（GPU）/ Google Colab（T4 等） / AutoDL 租用 GPU** 上手动执行，再把输出结果回填到 `docs/09-gpu-labs.md` 的结果记录表。
>
> ✅ **2027-01-02 已实测**：Colab 一次性 T4 会话跑通全部 4 个实验（自动释放），数据见 `docs/09-gpu-labs.md` §4 与 `docs/github_action/2027-01-02-gpu-labs-colab-t4.md`。
> 两种自动提交驱动：`labs/gpu/colab/run_colab_oneshot.py`（`colab run --gpu T4 ...`）与 `labs/gpu/kaggle/`（Kaggle CLI 数据集 + 脚本 kernel，见 `labs/gpu/kaggle/README.md`）。

## 目录

```
labs/gpu/
├── README.md                              # 本文件：怎么在三个平台上跑
├── triton/
│   ├── requirements.txt                   # torch + triton（平台一般已预装）
│   ├── 01_fused_softmax.py                # Triton 融合 softmax：正确性 + 带宽
│   ├── 02_flash_attention_lite.py         # Triton online-softmax 注意力（非因果，单 query 行）
│   └── 03_kv_cache_bench.py               # PyTorch：有/无 KV Cache 的解码吞吐对比
├── cuda/
│   ├── 01_softmax.cu                      # CUDA C++：row-wise softmax kernel + correctness + 计时
│   └── README.md
├── colab/
│   └── run_colab_oneshot.py               # [GPU] Colab CLI 一次性会话驱动：clone 仓库 → 跑完所有实验 → 自动释放
└── kaggle/
    ├── README.md                          # [GPU] Kaggle CLI 提交流程（私有 dataset + 脚本 kernel）
    ├── run_gpu_labs.py                    # Kaggle kernel 入口（code_file）
    ├── kernel-metadata.json               # kernel: wdidada/llm-learning-notes-gpu-run（T4 x2，不联网）
    └── dataset-metadata.json              # dataset: wdidada/llm-learning-notes-gpu-labs（labs/gpu 快照）
```

> 实测命令（WSL，repo 已 push 到 main 之后）：
> ```
> colab run --gpu T4 --timeout 600 -s llm-learning-gpu labs/gpu/colab/run_colab_oneshot.py
> ```

## 三个平台怎么跑

### Kaggle Notebooks（免费 GPU：T4 x2 / P100，额度每周刷新）

1. 新建 Notebook → 右侧 **Settings → Accelerator 选 GPU (T4 x2)**
2. 验证：`!nvidia-smi`、`import torch; print(torch.cuda.is_available())`
3. 上传或 clone 本仓库后：
   ```
   !pip -q install triton
   !python labs/gpu/triton/01_fused_softmax.py
   ```
4. 记录输出的最大误差、耗时、显存；填入 `docs/09-gpu-labs.md`

### Google Colab（免费 T4；Pro 有 L4 / A100）

1. **Runtime → Change runtime type → T4 GPU**（或更高）
2. 把脚本内容贴进 cell 或 `!git clone` 本仓库后执行
3. CUDA C++ 示例：
   ```
   !nvcc -O2 -o softmax labs/gpu/cuda/01_softmax.cu
   !./softmax
   ```

### AutoDL（按小时租用，可选 RTX 4090 / 5090 / L40S / A100 等）

1. 选含 **CUDA 12.x + PyTorch 2.x** 的基础镜像
2. SSH / JupyterLab 进入实例，`git clone` 或上传本仓库
3. 执行同上的 `python ...` / `nvcc ...` 命令

> 任何平台：先确认 `torch.cuda.is_available()` 为 True；Triton 随 PyTorch 2.x 自带，版本不匹配时 `pip install -U triton`。

## 结果记录模板（回填到 docs/09-gpu-labs.md）

| 脚本 | GPU 平台/型号 | 结果（误差 / 吞吐 / 耗时） | 备注 |
| --- | --- | --- | --- |
| 01_fused_softmax.py | Colab T4 | max_abs_err=?, triton_ms=?, torch_ms=? | |
| 02_flash_attention_lite.py | Kaggle T4x2 | max_abs_err=?, 单次 us=? | |
| 03_kv_cache_bench.py | AutoDL 4090 | cache_tok/s=?, no_cache_tok/s=? | |
| cuda/01_softmax.cu | Colab T4 | sum_check_bad=0, avg_ms=? | |
