"""GRPO (Group Relative Policy Optimization) core math, NumPy only.

Maps to docs/02-modern-llm-engineering.md §A (post-training: RLHF -> DPO -> GRPO/RLVR)
and docs/06-2026-sota-labs.md §1.

Reference:
- Shao et al., DeepSeekMath (2024) §4.1: GRPO drops the critic and uses the
  group-mean reward as the baseline.
- DeepSeek-V3 / DeepSeek-R1 (2024-2025) and DAPO (2025) keep the same shape:
  reward comes from a *verifier* (exact match / unit test / math checker) and
  the loss is PPO-clipped on the probability ratio with a per-token KL penalty
  towards a frozen reference policy.
"""
from __future__ import annotations

import numpy as np


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(log_softmax(logits, axis=axis))


def group_relative_advantage(rewards: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalise rewards inside each group: A_i = (r_i - mean(r)) / (std(r) + eps).

    `rewards` has shape (..., G); the group axis is the last one.
    A group whose rewards are all equal gets zero advantage everywhere.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    mean = rewards.mean(axis=-1, keepdims=True)
    std = rewards.std(axis=-1, keepdims=True)
    adv = (rewards - mean) / (std + eps)
    return np.where(std < 1e-12, 0.0, adv)


def k3_kl(logp: np.ndarray, ref_logp: np.ndarray) -> np.ndarray:
    """Schulman's k3 unbiased-ish KL estimator: exp(u) - u - 1 with u = logp_ref - logp.

    Always >= 0, equals 0 when the policy equals the reference, and behaves like
    u^2 / 2 for small u (quadratic penalty, low variance).
    """
    u = ref_logp - logp
    return np.exp(u) - u - 1.0


def grpo_context_loss_grad(
    logits: np.ndarray,
    token_ids: np.ndarray,
    old_logp: np.ndarray,
    ref_logp: np.ndarray,
    advantage: np.ndarray,
    clip_eps: float = 0.2,
    beta: float = 0.01,
) -> tuple[float, np.ndarray, dict]:
    """GRPO loss and its gradient w.r.t. `logits` for ONE context, G sampled completions.

    Shapes: logits (V,), token_ids (G,), old_logp / ref_logp / advantage (G,).

    loss = -mean_i min(r_i * A_i, clip(r_i, 1-eps, 1+eps) * A_i) + beta * mean_i KL_k3_i
    with r_i = exp(logp_i - old_logp_i); old_logp is treated as a constant (sampling
    time policy), ref_logp comes from the frozen reference model.

    Returns (loss, grad_logits, stats).
    """
    logits = np.asarray(logits, dtype=np.float64)
    logp_all = log_softmax(logits)
    logp = logp_all[token_ids]
    prob = np.exp(logp_all)

    ratio = np.exp(logp - old_logp)
    unclipped = ratio * advantage
    clipped_ratio = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    clipped = clipped_ratio * advantage
    surr = np.minimum(unclipped, clipped)

    kl = k3_kl(logp, ref_logp)
    loss = -float(surr.mean()) + beta * float(kl.mean())

    G = len(token_ids)
    # d min(r*A, clip(r)*A) / d logp: unclipped branch if it is the smaller one, else 0
    d_surr_d_logp = np.where(unclipped <= clipped, unclipped, 0.0)
    # d KL_k3 / d logp = 1 - exp(ref_logp - logp)
    d_kl_d_logp = 1.0 - np.exp(ref_logp - logp)
    d_loss_d_logp = (-d_surr_d_logp + beta * d_kl_d_logp) / G

    onehot = np.zeros((G, len(logits)), dtype=np.float64)
    onehot[np.arange(G), token_ids] = 1.0
    grad = ((d_loss_d_logp[:, None]) * (onehot - prob[None, :])).sum(axis=0)

    clip_frac = float(np.mean(unclipped > clipped))
    stats = {
        "ratio_mean": float(ratio.mean()),
        "kl_mean": float(kl.mean()),
        "clip_frac": clip_frac,
        "surr_mean": float(surr.mean()),
    }
    return loss, grad, stats
