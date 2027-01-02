"""GRPO training loop on the tiny RLVR task (NumPy, CPU-only, deterministic)."""
from __future__ import annotations

import numpy as np

from .env import ModAddEnv
from .grpo import grpo_context_loss_grad, group_relative_advantage, log_softmax, softmax


def train_grpo(
    digits: int = 5,
    steps: int = 200,
    group: int = 8,
    lr: float = 1.0,
    clip_eps: float = 0.2,
    beta: float = 0.01,
    epochs: int = 2,
    batch: int | None = None,
    seed: int = 0,
) -> dict:
    """Train a tabular policy (one logits row per context) with GRPO.

    - policy: logits table (num_contexts, vocab), initialised to zeros (uniform)
    - reference policy: logits table of zeros, frozen (so ref_logp = -log(vocab))
    - each step: sample G completions per context from the *sampling* policy, reward =
      exact match, advantage = group normalised reward; then do `epochs` gradient
      steps on the same sampled group (GRPO's `mu` inner epochs).  `old_logp` is the
      sampling-time log-prob, so after the first inner update the ratio drifts away
      from 1 and the PPO-style clip actually starts to act.
    """
    rng = np.random.default_rng(seed)
    env = ModAddEnv(digits=digits)
    logits = np.zeros((env.num_contexts, env.vocab), dtype=np.float64)
    ref_logits = np.zeros_like(logits)
    B = batch or env.num_contexts

    history: list[float] = []
    acc_history: list[float] = [env.accuracy(logits)]
    stats_last: dict = {}
    clip_fracs: list[float] = []

    for _ in range(steps):
        ctx_ids, token_ids, rewards = env.sample(rng, group=group, batch=B)
        adv = group_relative_advantage(rewards)                       # (B, G)
        # sampling-time policy log-probs are frozen for all inner epochs
        old_logp = np.take_along_axis(log_softmax(logits[ctx_ids]), token_ids, axis=1)
        ref_logp = np.take_along_axis(log_softmax(ref_logits[ctx_ids]), token_ids, axis=1)

        total_loss = 0.0
        for _ in range(epochs):
            grad = np.zeros_like(logits)
            total_loss = 0.0
            for j, c in enumerate(ctx_ids):
                loss, g, st = grpo_context_loss_grad(
                    logits[c], token_ids[j], old_logp[j], ref_logp[j], adv[j],
                    clip_eps=clip_eps, beta=beta,
                )
                total_loss += loss
                grad[c] += g
                stats_last = st
                clip_fracs.append(st["clip_frac"])
            logits -= lr * grad / B

        history.append(total_loss / B)
        acc_history.append(env.accuracy(logits))

    return {
        "logits": logits,
        "loss_history": history,
        "acc_history": acc_history,
        "acc_before": acc_history[0],
        "acc_after": acc_history[-1],
        "clip_frac_mean": float(np.mean(clip_fracs)),
        "last_stats": stats_last,
    }


def greedy_action_entropy(logits: np.ndarray) -> float:
    """Mean entropy (nats) of the policy — shrinks as RLVR sharpens the distribution."""
    p = softmax(logits, axis=-1)
    return float(-(p * np.log(p + 1e-12)).sum(axis=-1).mean())
