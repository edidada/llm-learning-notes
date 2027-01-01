"""A minimal GPT-style decoder-only transformer in NumPy (forward only).

Modern ingredients demonstrated (industrial baseline ~2026/2027):
- RMSNorm (pre-norm residual blocks)
- RoPE (rotary position embedding)
- Causal self-attention with optional GQA (grouped-query attention)
- SwiGLU feed-forward network
- KV cache for O(1)-per-token incremental decoding

Weights are random: the point is to show the *mechanics* (shape, mask,
cache equivalence), not to produce meaningful text.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 64
    d_model: int = 32
    n_head: int = 4
    n_kv_head: int = 2
    n_layer: int = 2
    d_ff: int = 64
    max_seq_len: int = 32
    rope_theta: float = 10000.0


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def apply_rope(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Rotary position embedding.

    x: (T, n_head, head_dim) float32; positions: (T,) ints.
    Pairs of channels (2i, 2i+1) are rotated by angle pos * theta^(-2i/d).
    """
    _, _, d = x.shape
    if d % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    half = d // 2
    freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float32) / d))  # (half,)
    angles = positions.astype(np.float32)[:, None] * freqs[None, :]  # (T, half)
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class KVCache:
    """Pre-allocated key/value cache for all layers.

    Layout per layer: (max_len, n_kv_head, head_dim).
    """

    def __init__(self, cfg: GPTConfig, max_len: int | None = None, dtype=np.float32):
        max_len = max_len or cfg.max_seq_len
        self.max_len = max_len
        self.length = 0
        self.head_dim = cfg.d_model // cfg.n_head
        self.k = [
            np.zeros((max_len, cfg.n_kv_head, self.head_dim), dtype=dtype)
            for _ in range(cfg.n_layer)
        ]
        self.v = [
            np.zeros((max_len, cfg.n_kv_head, self.head_dim), dtype=dtype)
            for _ in range(cfg.n_layer)
        ]


class CausalSelfAttention:
    def __init__(self, cfg: GPTConfig, rng: np.random.Generator):
        if cfg.d_model % cfg.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if cfg.n_head % cfg.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        scale = 0.02
        self.wq = rng.normal(0, scale, (cfg.d_model, cfg.n_head * self.head_dim)).astype(np.float32)
        self.wk = rng.normal(0, scale, (cfg.d_model, cfg.n_kv_head * self.head_dim)).astype(np.float32)
        self.wv = rng.normal(0, scale, (cfg.d_model, cfg.n_kv_head * self.head_dim)).astype(np.float32)
        self.wo = rng.normal(0, scale, (cfg.d_model, cfg.d_model)).astype(np.float32)

    def __call__(
        self,
        x: np.ndarray,
        positions: np.ndarray,
        cache: KVCache | None = None,
        layer_idx: int = 0,
    ) -> np.ndarray:
        t = x.shape[0]
        q = (x @ self.wq).reshape(t, self.n_head, self.head_dim)
        k = (x @ self.wk).reshape(t, self.n_kv_head, self.head_dim)
        v = (x @ self.wv).reshape(t, self.n_kv_head, self.head_dim)

        q = apply_rope(q, positions, self.cfg.rope_theta)
        k = apply_rope(k, positions, self.cfg.rope_theta)

        if cache is not None:
            pos0 = cache.length
            end = pos0 + t
            if end > cache.max_len:
                raise ValueError("KV cache overflow: sequence exceeds max_seq_len")
            cache.k[layer_idx][pos0:end] = k
            cache.v[layer_idx][pos0:end] = v
            k_all = cache.k[layer_idx][:end]
            v_all = cache.v[layer_idx][:end]
        else:
            k_all, v_all = k, v

        rep = self.n_head // self.n_kv_head
        if rep > 1:
            k_all = np.repeat(k_all, rep, axis=1)
            v_all = np.repeat(v_all, rep, axis=1)

        # (n_head, T, head_dim)
        qh = np.transpose(q, (1, 0, 2))
        kh = np.transpose(k_all, (1, 0, 2))
        vh = np.transpose(v_all, (1, 0, 2))

        scores = qh @ np.transpose(kh, (0, 2, 1))
        scores = scores / np.float32(np.sqrt(self.head_dim))

        key_pos = np.arange(k_all.shape[0])
        mask = key_pos[None, :] > positions[:, None]  # (T, Tk): future keys blocked
        scores = np.where(mask[None, :, :], np.float32(-1e9), scores)

        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / probs.sum(axis=-1, keepdims=True)

        out = probs @ vh  # (n_head, T, head_dim)
        out = np.transpose(out, (1, 0, 2)).reshape(t, self.n_head * self.head_dim)
        return out @ self.wo


class MLP:
    """SwiGLU feed-forward: W_down(silu(x W_gate) * (x W_up))."""

    def __init__(self, cfg: GPTConfig, rng: np.random.Generator):
        scale = 0.02
        self.w_gate = rng.normal(0, scale, (cfg.d_model, cfg.d_ff)).astype(np.float32)
        self.w_up = rng.normal(0, scale, (cfg.d_model, cfg.d_ff)).astype(np.float32)
        self.w_down = rng.normal(0, scale, (cfg.d_ff, cfg.d_model)).astype(np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (silu(x @ self.w_gate) * (x @ self.w_up)) @ self.w_down


class Block:
    def __init__(self, cfg: GPTConfig, rng: np.random.Generator):
        self.ln1 = np.ones(cfg.d_model, dtype=np.float32)
        self.attn = CausalSelfAttention(cfg, rng)
        self.ln2 = np.ones(cfg.d_model, dtype=np.float32)
        self.mlp = MLP(cfg, rng)

    def __call__(self, x, positions, cache, layer_idx):
        x = x + self.attn(rms_norm(x, self.ln1), positions, cache, layer_idx)
        x = x + self.mlp(rms_norm(x, self.ln2))
        return x


class GPT:
    def __init__(self, cfg: GPTConfig, seed: int = 0):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        self.wte = rng.normal(0, 0.02, (cfg.vocab_size, cfg.d_model)).astype(np.float32)
        self.blocks = [Block(cfg, rng) for _ in range(cfg.n_layer)]
        self.ln_f = np.ones(cfg.d_model, dtype=np.float32)
        self.lm_head = rng.normal(0, 0.02, (cfg.d_model, cfg.vocab_size)).astype(np.float32)

    def forward(self, idx, cache: KVCache | None = None) -> np.ndarray:
        """Return logits of shape (T, vocab_size) for the given token ids."""
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        t = idx.shape[0]
        offset = 0 if cache is None else cache.length
        if offset + t > self.cfg.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")
        if t > self.cfg.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")
        positions = np.arange(offset, offset + t)
        x = self.wte[idx]
        for layer_idx, blk in enumerate(self.blocks):
            x = blk(x, positions, cache, layer_idx)
        x = rms_norm(x, self.ln_f)
        logits = x @ self.lm_head
        if cache is not None:
            cache.length += t
        return logits
