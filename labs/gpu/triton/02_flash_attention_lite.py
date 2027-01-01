"""[GPU] Triton non-causal attention forward pass (FlashAttention math, simplified).

One program per (batch*head, query row). Loops over key blocks with online
softmax (running max m, running sum l, accumulator acc) so the N x N score
matrix is never materialised.  Shapes: q,k,v: (B, H, N, D) contiguous fp16.

Run on a GPU machine:  python 02_flash_attention_lite.py
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def attention_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    stride_qb, stride_qh, stride_qn,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_ob, stride_oh, stride_on,
    H, N, D,
    sm_scale,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)    # query row index
    pid_bh = tl.program_id(1)   # batch * head index
    b = pid_bh // H
    h = pid_bh % H

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    q_base = q_ptr + b * stride_qb + h * stride_qh + pid_m * stride_qn
    q = tl.load(q_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N

        k_base = k_ptr + b * stride_kb + h * stride_kh
        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1) * sm_scale
        qk = tl.where(n_mask, qk, float("-inf"))

        block_max = tl.max(qk, axis=0)
        new_m = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - new_m)
        p = tl.exp(qk - new_m)

        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_base = v_ptr + b * stride_vb + h * stride_vh
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = new_m

    o = acc / l_i
    o_base = o_ptr + b * stride_ob + h * stride_oh + pid_m * stride_on
    tl.store(o_base + offs_d, o, mask=d_mask)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_n: int = 64) -> torch.Tensor:
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    B, H, N, D = q.shape
    o = torch.empty_like(q)
    block_d = triton.next_power_of_2(D)
    grid = (N, B * H)
    attention_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        H, N, D,
        1.0 / (D ** 0.5),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return o


def torch_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = 1.0 / (q.size(-1) ** 0.5)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    p = torch.softmax(scores, dim=-1)
    return torch.matmul(p, v.float()).to(q.dtype)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: run this on Kaggle / Colab / AutoDL GPU runtime")

    torch.manual_seed(0)
    B, H, N, D = 2, 4, 128, 64
    dtype = torch.float16
    q = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
    k = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
    v = torch.randn(B, H, N, D, device="cuda", dtype=dtype)

    out = attention(q, k, v)
    ref = torch_reference(q, k, v)
    max_abs_err = (out.float() - ref.float()).abs().max().item()
    print(f"[gpu-attention] B={B} H={H} N={N} D={D} dtype=fp16 max_abs_err={max_abs_err:.3e}")

    for block_n in (32, 64, 128):
        ms = triton.testing.do_bench(lambda: attention(q, k, v, block_n))
        print(f"[gpu-attention] BLOCK_N={block_n}: {ms:.4f} ms")


if __name__ == "__main__":
    main()
