"""DPO (Direct Preference Optimization) loss and its gradient, from scratch.

For a preference pair (chosen y_w, rejected y_l):

    margin = beta * [(log pi(y_w) - log pi_ref(y_w)) - (log pi(y_l) - log pi_ref(y_l))]
    loss   = -log sigmoid(margin) = softplus(-margin)

Gradient w.r.t. the policy logits theta (for a categorical policy over K tokens):
    dL/dtheta = -sigmoid(-margin) * beta * (onehot(chosen) - onehot(rejected))
"""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def log_softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max()
    return shifted - np.log(np.exp(shifted).sum())


def dpo_pair_loss(
    logp_chosen: float,
    logp_rejected: float,
    ref_logp_chosen: float,
    ref_logp_rejected: float,
    beta: float = 0.1,
) -> float:
    margin = beta * ((logp_chosen - ref_logp_chosen) - (logp_rejected - ref_logp_rejected))
    return float(np.logaddexp(0.0, -margin))


def dpo_grad_logits(
    theta: np.ndarray,
    ref_theta: np.ndarray,
    pairs: list[tuple[int, int]],
    beta: float = 0.1,
) -> tuple[float, np.ndarray]:
    """Return (mean loss, gradient wrt ``theta``) for a categorical policy.

    ``pairs`` is a list of (chosen_token, rejected_token).
    """
    theta = np.asarray(theta, dtype=np.float64)
    ref_theta = np.asarray(ref_theta, dtype=np.float64)
    ls = log_softmax(theta)
    ls_ref = log_softmax(ref_theta)

    total_loss = 0.0
    grad = np.zeros_like(theta)
    for chosen, rejected in pairs:
        margin = beta * ((ls[chosen] - ls_ref[chosen]) - (ls[rejected] - ls_ref[rejected]))
        total_loss += float(np.logaddexp(0.0, -margin))
        d_loss_d_margin = -sigmoid(-margin)
        onehot_w = np.zeros_like(theta)
        onehot_w[chosen] = 1.0
        onehot_l = np.zeros_like(theta)
        onehot_l[rejected] = 1.0
        grad += d_loss_d_margin * beta * (onehot_w - onehot_l)

    n = max(len(pairs), 1)
    return total_loss / n, grad / n
