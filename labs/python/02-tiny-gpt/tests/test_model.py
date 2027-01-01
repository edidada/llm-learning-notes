"""Tests for the NumPy tiny GPT: causality, KV cache, RoPE, sampling."""
from __future__ import annotations

import numpy as np
import pytest

from llmlab_tinygpt import GPT, GPTConfig, KVCache, apply_rope, generate, rms_norm, softmax


def small_cfg(**overrides) -> GPTConfig:
    base = dict(vocab_size=32, d_model=16, n_head=4, n_kv_head=2, n_layer=2, d_ff=32, max_seq_len=16)
    base.update(overrides)
    return GPTConfig(**base)


def test_rms_norm_has_unit_rms():
    x = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    w = np.ones(2, dtype=np.float32)
    y = rms_norm(x, w)
    rms = np.sqrt(np.mean(y * y, axis=-1))
    assert np.allclose(rms, 1.0, atol=1e-4)


def test_rope_preserves_norm_and_relative_position():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(1, 1, 8)).astype(np.float32)
    k = rng.normal(size=(1, 1, 8)).astype(np.float32)

    def rotated_dot(pos_q: int, pos_k: int) -> float:
        rq = apply_rope(q, np.array([pos_q]), 10000.0)
        rk = apply_rope(k, np.array([pos_k]), 10000.0)
        return float(np.sum(rq * rk))

    # norm preserved
    rq0 = apply_rope(q, np.array([5]), 10000.0)
    assert np.allclose(np.linalg.norm(rq0), np.linalg.norm(q), atol=1e-5)

    # dot product depends only on the relative offset
    for offset in (1, 3, 7):
        d0 = rotated_dot(0, offset)
        d1 = rotated_dot(4, 4 + offset)
        d2 = rotated_dot(9, 9 + offset)
        assert d0 == pytest.approx(d1, abs=1e-3)
        assert d0 == pytest.approx(d2, abs=1e-3)


def test_causal_mask_blocks_future_tokens():
    model = GPT(small_cfg(), seed=0)
    ids = [1, 5, 3, 9, 2, 7]
    full = model.forward(ids)
    prefix = model.forward(ids[:4])
    assert np.allclose(full[:4], prefix, atol=1e-5)


def test_kv_cache_matches_full_forward():
    cfg = small_cfg()
    model = GPT(cfg, seed=1)
    ids = [1, 5, 3, 9, 2, 7, 4]
    full = model.forward(ids)

    cache = KVCache(cfg)
    stepped = np.stack([model.forward([tok], cache=cache)[0] for tok in ids])
    assert cache.length == len(ids)
    assert np.allclose(full, stepped, atol=1e-4, rtol=1e-4)


def test_kv_cache_supports_chunked_prefill():
    cfg = small_cfg()
    model = GPT(cfg, seed=2)
    ids = [1, 5, 3, 9, 2, 7, 4]
    full = model.forward(ids)

    cache = KVCache(cfg)
    part1 = model.forward(ids[:3], cache=cache)
    part2 = model.forward(ids[3:5], cache=cache)
    part3 = model.forward(ids[5:], cache=cache)
    stacked = np.concatenate([part1, part2, part3], axis=0)
    assert np.allclose(full, stacked, atol=1e-4, rtol=1e-4)


def test_kv_cache_overflow_raises():
    cfg = small_cfg(max_seq_len=8)
    model = GPT(cfg, seed=0)
    cache = KVCache(cfg, max_len=8)
    model.forward([1, 2, 3, 4, 5], cache=cache)
    with pytest.raises(ValueError):
        model.forward([1, 2, 3, 4, 5], cache=cache)


def test_softmax_temperature_and_top_k_and_top_p():
    logits = np.array([2.0, 1.0, 0.0, -1.0])

    p = softmax(logits, temperature=1.0)
    assert p.sum() == pytest.approx(1.0)
    assert np.argsort(p)[-1] == 0

    p_k1 = softmax(logits, top_k=1)
    assert p_k1[0] == pytest.approx(1.0)
    assert p_k1.sum() == pytest.approx(1.0)

    p_cold = softmax(logits, temperature=0.01)
    assert p_cold[0] > 0.999
    p_hot = softmax(logits, temperature=10.0)
    assert p_hot[0] < softmax(logits)[0]

    p_p = softmax(logits, top_p=0.7)
    assert p_p[0] > 0.0
    assert np.count_nonzero(p_p) < 4
    assert p_p.sum() == pytest.approx(1.0)


def test_generate_with_and_without_cache_are_identical():
    cfg = small_cfg()
    model = GPT(cfg, seed=3)
    prompt = [1, 2, 3]
    a = generate(model, prompt, 6, temperature=0.9, top_k=10, seed=5, use_cache=True)
    b = generate(model, prompt, 6, temperature=0.9, top_k=10, seed=5, use_cache=False)
    assert a == b
    assert len(a) == 6
    assert all(0 <= t < cfg.vocab_size for t in a)


def test_greedy_sampling_is_argmax():
    logits = np.array([0.1, 3.0, 0.2])
    probs = softmax(logits, temperature=1e-8)
    rng = np.random.default_rng(0)
    assert int(np.argmax(ll := probs)) == 1
    assert rng.choice(3, p=probs) == 1
