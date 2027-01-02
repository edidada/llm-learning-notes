# labs/gpu/kaggle · 用 Kaggle 免费 GPU 跑 GPU 实验（脚本 kernel + 私有数据集）

> 参考：`D:\develops\git\github\kaggle_scripts\README.md`（Kaggle CLI 安装与凭据）与 `colab_scripts\Kaggle与Colab对比及访问指南.md`
> 结论：Kaggle CLI 装在 **WSL Ubuntu**（`~/.local/bin/kaggle`，CLI 2.2.6），凭据是新版 `~/.kaggle/access_token`（`chmod 600`，Kaggle 设置页 Create New Token 得到）。
> 本地 Win11 / WSL **不编译、不跑 GPU 代码**：这里只是把 `labs/gpu/` 打包上传并提交给 Kaggle 的 GPU 队列，运行发生在 Kaggle 容器里。

## 提交链路（两步）

```
labs/gpu/{triton,cuda,README.md}  ──►  Kaggle 私有 Dataset  wdidada/llm-learning-notes-gpu-labs  (挂载到 /kaggle/input/llm-learning-notes-gpu-labs)
labs/gpu/kaggle/{run_gpu_labs.py,kernel-metadata.json}  ──►  Kaggle script Kernel  wdidada/llm-learning-notes-gpu-run  (GPU T4 x2)
                                                              └─ 输出 /kaggle/working/gpu_lab_results.{md,json}
```

- 复用已有 Dataset：在同名 Dataset 上 `kaggle datasets version -p <dir> -m "msg" -r zip` 即可发新版本，kernel 不用改。
- kernel 里 `enable_internet: false`，不依赖 Kaggle 容器联网；torch / triton / nvcc 用镜像预装。
- kernel 跑完用 `kaggle kernels output` 把 `gpu_lab_results.md` / `.json` 拉回来，再把数字回填到 `docs/09-gpu-labs.md`。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `run_gpu_labs.py` | Kaggle kernel 入口（`code_file`）：打印环境（GPU 型号、torch/triton 版本、nvcc），依次运行 3 个 Triton 脚本 + 编译运行 CUDA 脚本，写出 `gpu_lab_results.md/json` |
| `kernel-metadata.json` | Kaggle kernel 元数据：`wdidada/llm-learning-notes-gpu-run`，`kernel_type: script`，`enable_gpu: true`，`dataset_sources: [wdidada/llm-learning-notes-gpu-labs]` |
| `dataset-metadata.json` | Kaggle dataset 元数据：`wdidada/llm-learning-notes-gpu-labs`，私有，CC0-1.0 |

## 复现命令（在 WSL Ubuntu 里执行）

```bash
REPO=/mnt/d/develops/git/github/LLM/llm-learning-notes
STAGE=/tmp/kgl && rm -rf $STAGE && mkdir -p $STAGE/dataset $STAGE/kernel

# 1) 数据集内容 = labs/gpu 下除 kaggle/ 以外的全部文件
cp -r $REPO/labs/gpu/triton $REPO/labs/gpu/cuda $REPO/labs/gpu/README.md $STAGE/dataset/
cp $REPO/labs/gpu/kaggle/dataset-metadata.json $STAGE/dataset/dataset-metadata.json
kaggle datasets create -p $STAGE/dataset -r zip          # 首次；之后发新版本用 datasets version -p ... -m "msg" -r zip
kaggle datasets status wdidada/llm-learning-notes-gpu-labs   # 等到 ready

# 2) 推 kernel（触发一次 GPU 运行）
cp $REPO/labs/gpu/kaggle/run_gpu_labs.py $REPO/labs/gpu/kaggle/kernel-metadata.json $STAGE/kernel/
kaggle kernels push -p $STAGE/kernel --accelerator NvidiaTeslaT4

# 3) 看状态 / 取结果
kaggle kernels status wdidada/llm-learning-notes-gpu-run
kaggle kernels output wdidada/llm-learning-notes-gpu-run -p /tmp/kgl/out -o
```

## 状态与注意事项

- `kaggle kernels status` 的输出：`KernelWorkerStatus.QUEUED` → `RUNNING` → `COMPLETE` / `ERROR`；免费 T4 队列在高峰时段可能排队很久（以前实测出现过长期 QUEUED）。
- 免费额度：T4 x2 约 30 小时/周（配额以账号 Settings 页为准）；脚本 kernel 跑完自动结束，不会空转占额度。
- 账号需完成手机验证才能使用 GPU；若 `push` 被拒绝并提示 verify phone，去 Kaggle Settings → Phone Verification 完成后再推。
- `~/.kaggle/access_token`、`kaggle.json` 是敏感凭据，不要提交到仓库。
- 如果 Kaggle 长时间排队，备选通道是 Colab CLI：`colab run --gpu T4 --timeout 600 ...`（见 `colab_scripts/`，之前的用法记录在 llm_infra_my 仓库）。
