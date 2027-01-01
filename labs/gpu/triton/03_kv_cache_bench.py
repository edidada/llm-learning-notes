"""[GPU] KV Cache benchmark: decode tokens/s with vs without KV cache (PyTorch).

A toy multi-layer attention decoder loop: one new token is generated per step.
- use_cache=True : K/V of the prefix are projected once and appended per step
- use_cache=False: every step re-projects the whole prefix (recompute)

Run on a GPU machine:  python 03_kv_cache_bench.py
"""
from __future__ import annotations

import time

import torch


def make_weights(n_layer: int, d_model: int, device: torch.device, dtype: torch.dtype):
    scale = d_model ** -0.5
    wq = [torch.randn(d_model, d_model, device=device, dtype=dtype) * scale for _ in range(n_layer)]
    wk = [torch.randn(d_model, d_model, device=device, dtype=dtype) * scale for _ in range(n_layer)]
    wv = [torch.randn(d_model, d_model, device=device, dtype=dtype) * scale for _ in range(n_layer)]
    wo = [torch.randn(d_model, d_model, device=device, dtype=dtype) * scale for _ in range(n_layer)]
    return wq, wk, wv, wo


def decode(use_cache: bool, n_steps: int, n_ctx: int, n_layer: int, n_head: int, d_model: int):
    device = torch.device("cuda")
    dtype = torch.float16
    head_dim = d_model // n_head
    wq, wk, wv, wo = make_weights(n_layer, d_model, device, dtype)

    prefix = torch.randn(n_ctx, d_model, device=device, dtype=dtype)
    x = torch.randn(1, d_model, device=device, dtype=dtype)  # current token hidden state

    cache_k = [None] * n_layer
    cache_v = [None] * n_layer

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    for _ in range(n_steps):
        h = x
        for layer in range(n_layer):
            q = (h @ wq[layer]).view(n_head, 1, head_dim)
            if use_cache:
                k_new = (h @ wk[layer]).view(1, n_head, head_dim).transpose(0, 1)
                v_new = (h @ wv[layer]).view(1, n_head, head_dim).transpose(0, 1)
                if cache_k[layer] is None:
                    k_prefix = (prefix @ wk[layer]).view(n_ctx, n_head, head_dim).transpose(0, 1)
                    v_prefix = (prefix @ wv[layer]).view(n_ctx, n_head, head_dim).transpose(0, 1)
                    cache_k[layer] = torch.cat([k_prefix, k_new], dim=1)
                    cache_v[layer] = torch.cat([v_prefix, v_new], dim=1)
                else:
                    cache_k[layer] = torch.cat([cache_k[layer], k_new], dim=1)
                    cache_v[layer] = torch.cat([cache_v[layer], v_new], dim=1)
                k_all, v_all = cache_k[layer], cache_v[layer]
            else:
                h_all = torch.cat([prefix, h], dim=0)  # (n_ctx+1, d_model)
                k_all = (h_all @ wk[layer]).view(-1, n_head, head_dim).transpose(0, 1)
                v_all = (h_all @ wv[layer]).view(-1, n_head, head_dim).transpose(0, 1)

            scores = (q @ k_all.transpose(-2, -1)) / (head_dim ** 0.5)
            probs = torch.softmax(scores, dim=-1)
            attn_out = (probs @ v_all).transpose(0, 1).reshape(1, d_model)
            h = attn_out @ wo[layer]

        x = h  # next step uses the output as its hidden state

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    return n_steps / elapsed, peak_mb


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: run this on Kaggle / Colab / AutoDL GPU runtime")

    n_steps, n_ctx, n_layer, n_head, d_model = 64, 512, 4, 8, 512
    for use_cache in (False, True):
        tok_per_s, peak_mb = decode(use_cache, n_steps, n_ctx, n_layer, n_head, d_model)
        label = "with_kv_cache   " if use_cache else "without_kv_cache"
        print(f"[gpu-kv-cache] {label}: {tok_per_s:8.2f} tok/s  peak_mem={peak_mb:7.1f} MB")


if __name__ == "__main__":
    main()
