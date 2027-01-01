# GitHub Actions 运行归档 · 2027-01-02 · 多语言 labs 首次 CI

- 仓库：`edidada/llm-learning-notes`（public，main）
- 触发提交：`fb4b920`（新增 6 语言 labs + 6 条 workflow + docs 05/09 + README 更新）
- 修复提交：`95821ae`（修复 C 单测 `w_scales` 布局：`float w_scales[ROWS][GROUP]` 行跨度 4 ≠ `matvec_int8` 期望的 `groups=2`，改用扁平 `[ROWS * groups]`）
- 运行时间（UTC）：2027-01-01 19:43 ~ 19:45（CST 2027-01-02 03:43 ~ 03:45）

## 结果总览

| Workflow | 运行 ID | 结论 | 关键输出 |
| --- | --- | --- | --- |
| ci-python.yml | 53189765888 | ✅ success | matrix 4 租：01-micrograd 7 passed、02-tiny-gpt 9 passed、03-rag-mini 7 passed、04-lora-dpo 5 passed（Python 3.12） |
| ci-cpp.yml | 53189765722 | ✅ success | `naive vs flash max abs diff: 5.960e-08`；`naive vs kv-cache decode max abs diff: 0.000e+00`；`out[0..3] = -0.1261 -0.0662 0.6934 -0.2743`（GoogleTest via FetchContent v1.15.2） |
| ci-rust.yml | 53189765758 | ✅ success | BPE 往返：`low lower 你好` → ids `[108, 256, 262, 32, 228, 189, 160, 229, 165, 189]` → 解码回原文；vector-search flat / ivf(nprobe=1/2) top3 均为 id 1,2,3（score 0.9998 / 0.9996 / 0.9976） |
| ci-go.yml | 53189765752 | ✅ success | go vet / go test / go build 全过；`TestSchedulerRespectsMaxBatchAndFinishesAll`、`TestSchedulerAdmitsWaitingWhenSlotFrees`、`TestTokenBucketBurstAndRefill`、`TestTrimToWindow`、`TestCompletionsNonStream`、`TestCompletionsStreamSSE` 等 PASS（Go 1.24） |
| ci-java.yml | 53189765738 | ✅ success | `Tests run: 6, Failures: 0, Errors: 0`，BUILD SUCCESS（Temurin 21 + Maven + JUnit 5.10.2） |
| ci-c.yml | 53189900943 | ✅ success（修复后） | ctest 1/1 Passed；demo：`[int8] scale=0.009843`、`[int4] scale=0.178571 packed bytes: f1 c3 96 02` |

## 失败与修复记录（ci-c）

- 首次运行 `53189765768`：`test_quant.c:123 matvec_int8 row 1: got -76.114059 ref 2.754211`
- 原因：测试里 `float w_scales[ROWS][GROUP]`（GROUP=4）的行跨度是 4 个 float，但 `matvec_int8` 按 `w_scales[r * groups + g]`（groups=2）寻址，row 1 读到了 row 0 的越界槽位
- 修复：`95821ae` 改为扁平 `float w_scales[ROWS * 2]`，按 `r * groups + g` 传参；重跑 `53189900943` 通过
- 教训：C 里「二维数组」只是语法糖，传给按扁平步长寻址的 API 时必须自己保证行跨度一致（或直接传扁平数组）

## 备注

- 全部 workflow 只用 `contents: read` 权限；push main + paths 过滤 + pull_request + workflow_dispatch 触发
- 运行器为 ubuntu-latest，有网络（C++ 的 GoogleTest 走 FetchContent 下载成功）
- 日志里 `actions/checkout@v4`、`setup-go@v5`、`setup-python@v5` 有 Node.js 20 弃用 warning，不影响结果；后续可升级到 v5/v6 消除
- GPU 实验（`labs/gpu/`）不进 CI，见 `docs/09-gpu-labs.md`
- 常用查看命令：
  ```
  gh run list -R edidada/llm-learning-notes
  gh run view <run-id> -R edidada/llm-learning-notes --log-failed
  gh run view <run-id> -R edidada/llm-learning-notes --log
  ```
