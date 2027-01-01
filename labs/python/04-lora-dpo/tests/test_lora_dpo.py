"""Tests for LoRA adapter and DPO loss/gradient/training."""
from __future__ import annotations

import numpy as np
import pytest

from llmlab_loradpo import LoRALinear, dpo_grad_logits, dpo_pair_loss, log_softmax, train_dpo
from llmlab_loradpo.train import make_preference_pairs, mean_margin


def test_lora_is_noop_at_init_and_matches_merged_after_update():
    rng = np.random.default_rng(0)
    layer = LoRALinear(16, 8, r=4, alpha=8.0, rng=rng)
    x = rng.normal(size=(3, 16)).astype(np.float32)

    # B initialized to zeros => adapter contributes nothing
    assert np.allclose(layer.forward(x), x @ layer.weight.T, atol=1e-6)

    # simulate a training step: B becomes non-zero
    layer.B = rng.normal(size=layer.B.shape).astype(np.float32) * 0.1
    out = layer.forward(x)
    merged = x @ layer.merged_weight().T
    assert np.allclose(out, merged, atol=1e-5)

    # scaling is alpha / r
    assert layer.scaling == pytest.approx(2.0)


def test_lora_trainable_param_count_is_small():
    layer = LoRALinear(1024, 1024, r=8, alpha=16.0, rng=np.random.default_rng(1))
    assert layer.num_trainable == 8 * 1024 * 2
    assert layer.trainable_ratio < 0.02
    assert len(layer.trainable_params) == 2


def test_log_softmax_and_pair_loss():
    logits = np.array([1.0, 2.0, 0.5])
    ls = log_softmax(logits)
    assert np.exp(ls).sum() == pytest.approx(1.0)
    assert ls.shape == (3,)

    # identical policy and reference => margin 0 => loss log(2)
    loss = dpo_pair_loss(-1.0, -2.0, -1.0, -2.0, beta=0.1)
    assert loss == pytest.approx(np.log(2.0))

    # policy prefers chosen more than reference does => positive margin => loss < log 2
    better = dpo_pair_loss(-0.5, -2.0, -1.0, -2.0, beta=0.1)
    assert better < np.log(2.0)


def test_dpo_gradient_matches_numeric_gradient():
    ref = np.array([0.4, -0.3, 0.2, 0.0])
    theta = np.array([0.1, 0.2, -0.1, 0.3])
    pairs = make_preference_pairs()
    beta = 0.1

    _, grad = dpo_grad_logits(theta, ref, pairs, beta)

    eps = 1e-6
    numeric = np.zeros_like(theta)
    for i in range(theta.shape[0]):
        t_plus = theta.copy()
        t_plus[i] += eps
        t_minus = theta.copy()
        t_minus[i] -= eps
        l_plus, _ = dpo_grad_logits(t_plus, ref, pairs, beta)
        l_minus, _ = dpo_grad_logits(t_minus, ref, pairs, beta)
        numeric[i] = (l_plus - l_minus) / (2 * eps)

    assert np.allclose(grad, numeric, atol=1e-5)


def test_dpo_training_increases_preferred_probability():
    ref = np.array([0.5, -0.5, 0.3, 0.0])
    pairs = make_preference_pairs()
    theta, losses = train_dpo(ref_logits=ref, pairs=pairs, steps=300, lr=0.5, beta=0.1)

    assert losses[-1] < losses[0]
    assert losses[-1] < 0.69
    assert mean_margin(theta, ref, pairs) > 0.0

    probs_before = np.exp(log_softmax(ref))
    probs_after = np.exp(log_softmax(theta))
    for chosen, rejected in pairs:
        assert probs_after[chosen] > probs_before[chosen] or probs_after[chosen] > probs_after[rejected]
