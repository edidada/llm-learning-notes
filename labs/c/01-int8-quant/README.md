# C 01 · int8 / int4 分组量化内核

> 对应 `docs/02-modern-llm-engineering.md` §B「量化 Quantization」。

## 目标

用纯 C（C11，无第三方库）实现大模型权重压缩最常用的两种对称分组量化，并验证误差界：

| 函数 | 说明 |
| --- | --- |
| `quantize_group_int8` / `dequantize_group_int8` | 每组 `amax/127` 定 scale，`round(x/scale)` 取 [-127,127] |
| `quantize_group_int4` / `dequantize_group_int4` | 每组 `amax/7` 定 scale，范围 [-7,7]，两个值打包进 1 字节（低 4 位在前） |
| `dot_int8` | int8×int8 → int32 累加（量化 matvec 的核心运算） |
| `matvec_int8` | 分组反量化 + int32 点积的量化矩阵乘 `y = W x` |

## 为什么需要分组（group-wise）

- 整层共享一个 scale：离群值（outlier）会把 scale 拉大，其余权重精度被牺牲
- 每 32 / 64 / 128 个权重一组各自算 scale：误差小得多，这也是 GPTQ / AWQ / llama.cpp 的通行做法
- 典型配置：**INT4 + group_size=32**（如 Qwen 的 GPTQ-Int4 版本）

## 误差界（测试里逐元素断言）

$$\text{|dequant(x) - x|} \le \frac{\text{scale}}{2}$$

（对称量化四舍五入到最近格点，最大误差为半个步长）

`matvec_int8` 对比浮点参考结果的容差为 `0.05 + 2% * |ref|`（同时包含权重与输入的量化误差）。

## 目录结构

```
01-int8-quant/
├── CMakeLists.txt          # 构建脚本：静态库 quant + demo_quant + test_quant（CTest）
├── include/quant.h         # 接口声明
├── src/quant.c             # 实现
├── src/demo.c              # 演示：打印 int8/int4 量化前后对比
└── tests/test_quant.c      # 6 个测试函数（断言宏 CHECK）
```

## 如何运行

由 `.github/workflows/ci-c.yml` 在 ubuntu-latest 上执行（gcc + cmake + ctest）：

```
cmake -S labs/c/01-int8-quant -B build/c -DCMAKE_BUILD_TYPE=Release
cmake --build build/c --parallel
ctest --test-dir build/c --output-on-failure
./build/c/demo_quant
```

## 与 Java 的类比

- `int32_t` 累加避免溢出 ≈ Java `int` 累加；`lrintf` 是默认的 round-half-to-even
- 指针 + 长度传参 ≈ Java 里传 `float[]` + offset/length，但 C 需要手工保证不越界（README 里所有长度都由调用方负责）
- 位操作打包 int4 ≈ Java 里 `(byte) ((lo & 0x0F) | (hi << 4))`，注意符号扩展

## 工业界对照

- llama.cpp 的 `ggml` 量化内核（Q4_0 / Q4_K / Q8_0）同样是分组 + scale + 位打包，只是带了 SIMD 指令（AVX2 / NEON）与更精细的 super-block 结构
- GPU 上的 W4A16 / W8A8 由 CUDA kernel 完成，算法与这里一致
- 测试思路（round-trip 误差界 + 数值参考对比）与生产量化库的单元测试同构
