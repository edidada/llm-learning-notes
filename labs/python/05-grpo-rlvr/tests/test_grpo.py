"""Tests for GRPO / RLVR core math and training."""
from __future__ import annotations

import numpy as np
import pytest

from llmlab_grpo import (
    ModAddEnv,
    greedy_action_entropy,
    grpo_context_loss_grad,
    group_relative_advantage,
    k3_kl,
    log_softmax,
    softmax,
    train_grpo,
)


def test_group_relative_advantage_properties():
    r = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], [2.0, 1.0, 0.0, 1.0]])
    a = group_relative_advantage(r)
    assert a.shape == r.shape
    # non-degenerate groups: zero mean, unit std (within eps tolerance)
    assert abs(a[0].mean()) < 1e-8 and abs(a[0].std() - 1.0) < 1e-5
    assert abs(a[2].mean()) < 1e-8 and abs(a[2].std() - 1.0) < 1e-5
    # all-equal group -> all-zero advantage (no learning signal)
    assert np.allclose(a[1], 0.0)
    # better reward always gets larger advantage
    assert a[0][0] > a[0][1]


def test_k3_kl_estimator():
    logp = np.array([-1.0, -2.0, -0.5])
    assert np.allclose(k3_kl(logp, logp), 0.0)
    ref = logp + np.array([0.3, -0.2, 1.0])
    kl = k3_kl(logp, ref)
    assert np.all(kl >= 0.0)
    # small-u regime: KL ~ u^2 / 2
    u = 1e-3
    assert abs(k3_kl(np.array([0.0]), np.array([u]))[0] - 0.5 * u * u) < 1e-9
    # gradient identity dKL/dlogp = 1 - exp(ref - logp)
    eps = 1e-6
    lp = np.array([-1.0])
    r = np.array([-0.7])
    num = (k3_kl(np.array([lp[0] + eps]), r)[0] - k3_kl(np.array([lp[0] - eps]), r)[0]) / (2 * eps)
    assert abs(num - (1.0 - np.exp(r[0] - lp[0]))) < 1e-6


def test_softmax_and_log_softmax_consistency():
    z = np.array([[0.1, -0.2, 2.0], [1.0, 1.0, 1.0]])
    assert np.allclose(np.exp(log_softmax(z)), softmax(z))
    assert np.allclose(softmax(z).sum(axis=-1), 1.0)


def test_loss_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    V, G = 5, 8
    logits = rng.normal(size=V)
    token_ids = rng.integers(0, V, size=G)
    old_logp = log_softmax(rng.normal(size=V))[token_ids]
    ref_logp = log_softmax(rng.normal(size=V))[token_ids]
    adv = group_relative_advantage(rng.integers(0, 2, size=G).astype(float))
    loss, grad, _ = grpo_context_loss_grad(logits, token_ids, old_logp, ref_logp, adv, clip_eps=0.2, beta=0.05)

    eps = 1e-6
    num = np.zeros_like(logits)
    for i in range(V):
        lp = logits.copy()
        lm = logits.copy()
        lp[i] += eps
        lm[i] -= eps
        f_plus = grpo_context_loss_grad(lp, token_ids, old_logp, ref_logp, adv, clip_eps=0.2, beta=0.05)[0]
        f_minus = grpo_context_loss_grad(lm, token_ids, old_logp, ref_logp, adv, clip_eps=0.2, beta=0.05)[0]
        num[i] = (f_plus - f_minus) / (2 * eps)
    assert np.allclose(grad, num, atol=1e-6), f"grad={grad} num={num}"
    assert np.isfinite(loss)


def test_clip_blocks_large_ratio_move():
    """With advantage > 0 and ratio > 1 + eps, the surrogate gradient is clipped to 0."""
    V, G = 3, 4
    logits = np.array([0.0, 0.0, 0.0])
    token_ids = np.zeros(G, dtype=int)               # all sampled token 0
    old_logp = np.full(G, np.log(1.0 / 3))           # sampling policy was uniform
    ref_logp = old_logp.copy()
    adv = np.full(G, 2.0)
    loss, grad, st = grpo_context_loss_grad(logits, token_ids, old_logp, ref_logp, adv, clip_eps=0.2, beta=0.0)
    # ratio == 1 exactly at the sampling point -> nothing is clipped, gradient pushes token 0 up
    assert st["clip_frac"] == 0.0
    assert grad[0] < 0.0 and grad[1] > 0.0
    # push logits so that ratio > 1.2: clipped branch becomes the min -> surrogate gradient 0
    logits_hi = np.array([1.0, 0.0, 0.0])             # p0 = 0.576, ratio = 0.576 / (1/3) = 1.73 > 1.2
    loss2, grad2, st2 = grpo_context_loss_grad(logits_hi, token_ids, old_logp, ref_logp, adv, clip_eps=0.2, beta=0.0)
    assert st2["clip_frac"] == 1.0
    assert np.allclose(grad2, 0.0)
    assert st2["ratio_mean"] > 1.2


def test_training_improves_verifiable_reward():
    # lr=4, epochs=8: the per-step logits move is lr * |dL/dlogp| / B ~ 4 * (A/G) / 16, so the
    # ratio only leaves [1-eps, 1+eps] (exp(+-0.182)) inside a step when lr and the number of
    # inner epochs are large enough; that is exactly when the PPO clip starts to bind.
    out = train_grpo(digits=4, steps=120, group=8, lr=4.0, epochs=8, seed=0)
    # uniform start: 1/4 = 25%
    assert out["acc_before"] == pytest.approx(0.25, abs=0.07)
    assert out["acc_after"] > 0.85, f"accuracy after GRPO too low: {out['acc_after']}"
    # note: the *total* loss is NOT expected to decrease: at step 0 both ratio == 1 and
    # KL(policy||ref) == 0, so the loss starts at ~0 and grows with the KL-to-reference term.
    # What must hold: finite per-step losses and a policy that has moved away from the reference.
    assert len(out["loss_history"]) == 120
    assert all(np.isfinite(v) for v in out["loss_history"])
    assert out["last_stats"]["kl_mean"] > 0.0
    # clip is exercised because epochs > 1 (ratio drifts from 1 after the first inner step)
    assert out["clip_frac_mean"] > 0.01, f"clip was never exercised: {out['clip_frac_mean']}"


def test_entropy_shrinks_after_training():
    out = train_grpo(digits=4, steps=80, group=8, lr=1.0, epochs=2, seed=1)
    assert greedy_action_entropy(out["logits"]) < np.log(4) * 0.8


def test_env_shapes_and_rewards():
    env = ModAddEnv(digits=5)
    rng = np.random.default_rng(3)
    ctx, tok, rew = env.sample(rng, group=6, batch=10)
    assert ctx.shape == (10,) and tok.shape == (10, 6) and rew.shape == (10, 6)
    assert set(np.unique(rew)).issubset({0.0, 1.0})
    ok = tok == env.targets[ctx][:, None]
    assert np.array_equal(rew, ok.astype(float))
