# C++ 01 · KV Cache 与在线 Softmax 注意力（FlashAttention 思想）

> 对应 `docs/02-modern-llm-engineering.md` §B：KV Cache / 推理优化。
> 语言：C++20；构建：CMake + FetchContent(GoogleTest)；测试：CTest。

## 目标

1. **KV Cache**：固定容量缓存，支持分块 `append`，越界抛 `std::out_of_range`
2. **`attention_decode`**：单 query token 对整段缓存做多头注意力（自回归解码一步）
3. **`attention_flash`**：把 key 按 `block_size` 分块流式处理，用 **online softmax**（running max `m`、running sum `l`、累加器 `acc`）避免保存完整 `len` 长度的分数向量 —— 这就是 FlashAttention 在 CPU 上的数学原型
4. 用 GoogleTest 验证：flash 结果 == naive 结果（不同 block_size）、cache decode == naive、溢出抛异常

## 目录结构

```
01-kv-cache-attention/
├── CMakeLists.txt                   # 构建脚本：libattention + demo + gtest 测试
├── include/attention.hpp
├── src/attention.cpp                # softmax_naive / attention_naive / KVCache / decode / flash
├── src/demo.cpp                     # 打印三种实现的最大绝对误差
└── tests/test_attention.cpp         # 5 个 TEST
```

## 核心公式（online softmax）

对每个 head，按块处理第 `j` 个 key block：

```
new_m = max(m, block_max)
alpha = exp(m - new_m)
acc  *= alpha                 # 重标定历史累加器
p_j   = exp(s_j - new_m)      # 本块权重
acc  += Σ p_j * v_j
l     = l * alpha + Σ p_j     # l 即 softmax 分母
m     = new_m
最终 out = acc / l
```

复杂度 O(len·d) 且不分配 `len` 长的 scores 数组（这里只留 `block_size` 的临时缓冲）；GPU 版把 `acc`、`m`、`l` 放在寄存器 / shared memory，是 FlashAttention 的 tiling 策略。测试断言 `attention_flash(block=1/3/8) == attention_naive`（atol 1e-5）。

## 如何运行

由 `.github/workflows/ci-cpp.yml` 执行：

```
cmake -S labs/cpp/01-kv-cache-attention -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp --parallel
ctest --test-dir build/cpp --output-on-failure
./build/cpp/demo_attention
```

## 与 Java 的类比

- `const float* k, v` + 偏移量 ↔ Java 里的 `FloatBuffer` / `float[]` + `offset`（但 C++ 的 `std::vector` 拥有内存，生命周期要自己管）
- `EXPECT_THROW(..., std::out_of_range)` ↔ JUnit `assertThrows`
- 值语义 + `std::vector` + `std::copy` ↔ Java 里的数组拷贝，区别是 C++ 有 RAII 无 GC

## 工业界对照

- vLLM 的 PagedAttention：把这里的连续缓存换成「按块分页的 KV 池」，解决显存碎片问题
- SGLang 的 RadixAttention：在 KV 之上再建前缀树，共享系统提示词的缓存
- FlashAttention 2/3（GPU）：与这里相同 的 online softmax 数学，区别是 GPU 上的 tiling 方向与并行策略
