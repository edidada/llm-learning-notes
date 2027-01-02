"""[GPU] Triton paged decode attention (vLLM PagedAttention math, GQA, D=64).

Decode = one query token per sequence attending over a KV cache that is stored
in fixed-size physical blocks scattered anywhere in memory:

    q          : (B, Hq, D)                    fp16
    k_cache    : (num_blocks, block_size, Hkv, D)  fp16
    v_cache    : (num_blocks, block_size, Hkv, D)  fp16
    block_tables: (B, max_blocks) int32   logical block i -> physical block id,
                                           -1 terminates the table
    context_lens: (B,) int32               number of valid tokens

One program per (batch, q_head). It walks the block table block by block with an
online softmax (running max m, running sum l, accumulator acc) and never
materialises the [context_len] score vector; GQA maps q head h to kv head
h // (Hq / Hkv). This is the workload that dominates LLM serving latency at
long context (2025-2026: vLLM v1 / FlashInfer paged decode kernels).

Run on a GPU machine:  python 04_paged_attention_decode.py
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def paged_attention_decode_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    block_tables_ptr, context_lens_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_ob, stride_oh,
    stride_btb,
    Hq,
    num_groups,
    sm_scale,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)          # row over B * Hq
    b = pid // Hq
    h = pid % Hq
    hkv = h // num_groups

    offs_d = tl.arange(0, BLOCK_D)  # D == BLOCK_D (64)
    q = tl.load(q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

    seq_len = tl.load(context_lens_ptr + b)
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    offs_s = tl.arange(0, BLOCK_SIZE)

    for start in range(0, seq_len, BLOCK_SIZE):
        logical_blk = start // BLOCK_SIZE
        phys = tl.load(block_tables_ptr + b * stride_btb + logical_blk)  # scalar int32
        phys_safe = tl.where(phys >= 0, phys, 0)

        pos = start + offs_s
        pos_mask = (pos < seq_len) & (phys >= 0)

        k_ptrs = (
            k_ptr
            + phys_safe * stride_kb
            + offs_s[:, None] * stride_ks
            + hkv * stride_kh
            + offs_d[None, :]
        )
        k = tl.load(k_ptrs, mask=pos_mask[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1) * sm_scale
        qk = tl.where(pos_mask, qk, float("-inf"))

        block_max = tl.max(qk, axis=0)
        new_m = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - new_m)   # first valid block: m_i = -inf -> alpha = 0
        p = tl.exp(qk - new_m)        # masked lanes: exp(-inf) = 0

        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_ptrs = (
            v_ptr
            + phys_safe * stride_vb
            + offs_s[:, None] * stride_vs
            + hkv * stride_vh
            + offs_d[None, :]
        )
        v = tl.load(v_ptrs, mask=pos_mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = new_m

    o = acc / l_i
    tl.store(o_ptr + b * stride_ob + h * stride_oh + offs_d, o)


def paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
) -> torch.Tensor:
    """Triton paged decode. Requires D == 64 and Hq % Hkv == 0 (GQA/MQA)."""
    q = q.contiguous()
    k_cache = k_cache.contiguous()
    v_cache = v_cache.contiguous()
    block_tables = block_tables.contiguous()
    context_lens = context_lens.contiguous()

    B, Hq, D = q.shape
    _, block_size, Hkv, Dk = k_cache.shape
    assert D == Dk == 64, "this lab kernel is specialised for head_dim == 64"
    assert Hq % Hkv == 0
    assert block_tables.shape[0] == B and context_lens.shape[0] == B

    o = torch.empty_like(q)
    grid = (B * Hq,)
    paged_attention_decode_kernel[grid](
        q, k_cache, v_cache, o,
        block_tables, context_lens,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        o.stride(0), o.stride(1),
        block_tables.stride(0),
        Hq,
        Hq // Hkv,
        1.0 / (D ** 0.5),
        BLOCK_SIZE=block_size,
        BLOCK_D=triton.next_power_of_2(D),
        num_warps=4,
    )
    return o


def torch_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
) -> torch.Tensor:
    """Gather-then-attend reference: materialises a contiguous [len, Hkv, D] KV per sequence."""
    B, Hq, D = q.shape
    _, block_size, Hkv, _ = k_cache.shape
    group = Hq // Hkv
    scale = 1.0 / (D ** 0.5)
    outs = []
    for b in range(B):
        L = int(context_lens[b].item())
        nb = (L + block_size - 1) // block_size
        blocks = block_tables[b, :nb].long()
        k = k_cache[blocks].reshape(-1, Hkv, D)[:L].float()     # (L, Hkv, D)
        v = v_cache[blocks].reshape(-1, Hkv, D)[:L].float()
        k = k.repeat_interleave(group, dim=1)                    # (L, Hq, D)
        v = v.repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,lhd->hl", q[b].float(), k) * scale
        p = torch.softmax(scores, dim=-1)
        o = torch.einsum("hl,lhd->hd", p, v)
        outs.append(o)
    return torch.stack(outs, 0).to(q.dtype)


def make_inputs(batch: int, hq: int, hkv: int, block_size: int, lens: list[int],
                num_blocks: int, d: int = 64, seed: int = 0, device: str = "cuda"):
    """Allocate a shuffled block pool and random block tables with -1 termination."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    k_cache = torch.randn(num_blocks, block_size, hkv, d, generator=g).to(device=device, dtype=torch.float16)
    v_cache = torch.randn(num_blocks, block_size, hkv, d, generator=g).to(device=device, dtype=torch.float16)
    max_blocks = (max(lens) + block_size - 1) // block_size
    perm = torch.randperm(num_blocks, generator=g)
    tables = torch.full((batch, max_blocks), -1, dtype=torch.int32)
    cursor = 0
    for b, L in enumerate(lens):
        nb = (L + block_size - 1) // block_size
        tables[b, :nb] = perm[cursor:cursor + nb].to(torch.int32)
        cursor += nb
    assert cursor <= num_blocks
    q = torch.randn(batch, hq, d, generator=g).to(device=device, dtype=torch.float16)
    return q, k_cache, v_cache, tables.to(device), torch.tensor(lens, dtype=torch.int32, device=device)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: run this on Kaggle / Colab / AutoDL GPU runtime")

    torch.manual_seed(0)
    block_size = 16
    Hq, Hkv, D = 8, 2, 64
    lens = [1, 17, 33, 50]  # single token, block boundary+1, multi-block, non-multiple of 16
    B = len(lens)
    num_blocks = sum((L + block_size - 1) // block_size for L in lens) + 4

    q, k_cache, v_cache, tables, ctx = make_inputs(B, Hq, Hkv, block_size, lens, num_blocks)
    out = paged_attention_decode(q, k_cache, v_cache, tables, ctx)
    ref = torch_reference(q, k_cache, v_cache, tables, ctx)
    max_abs_err = (out.float() - ref.float()).abs().max().item()
    print(f"[gpu-paged-attn] B={B} Hq={Hq} Hkv={Hkv} D={D} block_size={block_size} lens={lens}")
    print(f"[gpu-paged-attn] block_tables=\n{tables.cpu().tolist()}")
    print(f"[gpu-paged-attn] max_abs_err vs torch gather reference = {max_abs_err:.3e}")
    assert max_abs_err < 2e-2, f"max_abs_err too large: {max_abs_err}"

    # GQA ratio 4: also check MQA-style Hkv == 1 quickly
    q1, k1, v1, t1, c1 = make_inputs(2, 8, 1, block_size, [27, 16], 8)
    err_mqa = (paged_attention_decode(q1, k1, v1, t1, c1).float()
               - torch_reference(q1, k1, v1, t1, c1).float()).abs().max().item()
    print(f"[gpu-paged-attn] MQA (Hkv=1) max_abs_err = {err_mqa:.3e}")
    assert err_mqa < 2e-2

    # Benchmark: decode batch at 1K context, Hq=32 / Hkv=8 / D=64, block_size=16
    Bb, Hqb, Hkvb, Lb = 16, 32, 8, 1024
    nb = (Lb + block_size - 1) // block_size
    qb, kb, vb, tb, cb = make_inputs(Bb, Hqb, Hkvb, block_size, [Lb] * Bb, Bb * nb + 2, seed=1)
    ms_triton = triton.testing.do_bench(
        lambda: paged_attention_decode(qb, kb, vb, tb, cb), warmup=25, rep=100
    )
    # bytes actually read: q + K + V (fp16) + O + tables
    kv_bytes = 2 * Bb * Lb * Hkvb * D * 2
    gbps = kv_bytes / (ms_triton * 1e-3) / 1e9
    print(f"[gpu-paged-attn] bench B={Bb} Hq={Hqb} Hkv={Hkvb} ctx={Lb}: triton {ms_triton:.4f} ms "
          f"(~{gbps:.1f} GB/s KV traffic)")

    try:
        ms_ref = triton.testing.do_bench(
            lambda: torch_reference(qb, kb, vb, tb, cb), warmup=10, rep=30
        )
        print(f"[gpu-paged-attn] bench torch gather reference: {ms_ref:.4f} ms "
              f"(speedup {ms_ref / ms_triton:.2f}x)")
    except Exception as e:  # noqa: BLE001
        print(f"[gpu-paged-attn] reference bench skipped: {e!r}")


if __name__ == "__main__":
    main()
