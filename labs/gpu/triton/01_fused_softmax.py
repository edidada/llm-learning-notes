"""[GPU] Triton fused softmax over the last dimension.

Maps to docs/01 §6 (softmax) + docs/02 §B (kernel fusion).
Run on a GPU machine (Kaggle / Colab / AutoDL):  python 01_fused_softmax.py
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    mask = col_offsets < n_cols

    # -inf outside the row so padding never wins the max / contributes to exp
    row = tl.load(input_ptrs, mask=mask, other=-float("inf"))
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    if n_cols > 65536:
        raise ValueError("row too wide for this single-block kernel")
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(n_cols)
    num_warps = 4 if block_size < 2048 else 8 if block_size < 8192 else 16
    softmax_kernel[(n_rows,)](
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: run this on Kaggle / Colab / AutoDL GPU runtime")

    torch.manual_seed(0)
    n_rows, n_cols = 1823 * 8, 781
    x = torch.randn(n_rows, n_cols, device="cuda", dtype=torch.float16)

    y_triton = softmax(x)
    y_torch = torch.softmax(x, dim=-1)
    max_abs_err = (y_triton - y_torch).abs().max().item()
    print(f"[gpu-softmax] shape={tuple(x.shape)} max_abs_err={max_abs_err:.3e}")

    ms_triton = triton.testing.do_bench(lambda: softmax(x))
    ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
    bytes_moved = x.numel() * x.element_size() * 2  # read + write
    print(f"[gpu-softmax] triton: {ms_triton:.4f} ms  ({bytes_moved / ms_triton / 1e6:.1f} GB/s)")
    print(f"[gpu-softmax] torch : {ms_torch:.4f} ms")


if __name__ == "__main__":
    main()
