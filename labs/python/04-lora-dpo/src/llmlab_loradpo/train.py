"""Train a toy categorical policy with DPO and watch the preference margin grow."""
from __future__ import annotations

import numpy as np

from .dpo import dpo_grad_logits, log_softmax


def make_preference_pairs() -> list[tuple[int, int]]:
    """Chosen token is preferred over rejected token."""
    return [(0, 1), (2, 3), (0, 2), (2, 1)]


def train_dpo(
    ref_logits=None,
    pairs: list[tuple[int, int]] | None = None,
    steps: int = 300,
    lr: float = 0.5,
    beta: float = 0.1,
) -> tuple[np.ndarray, list[float]]:
    """Full-batch gradient descent on the DPO objective.

    Starts from the reference (SFT) policy, as RLHF/DPO does in practice.
    """
    if ref_logits is None:
        ref_logits = np.array([0.5, -0.5, 0.3, 0.0])
    if pairs is None:
        pairs = make_preference_pairs()
    ref = np.asarray(ref_logits, dtype=np.float64)
    theta = ref.copy()
    losses: list[float] = []
    for _ in range(steps):
        loss, grad = dpo_grad_logits(theta, ref, pairs, beta)
        theta = theta - lr * grad
        losses.append(loss)
    return theta, losses


def mean_margin(theta: np.ndarray, ref: np.ndarray, pairs, beta: float = 0.1) -> float:
    ls = log_softmax(theta)
    ls_ref = log_softmax(ref)
    margins = [
        beta * ((ls[w] - ls_ref[w]) - (ls[l] - ls_ref[l]))
        for w, l in pairs
    ]
    return float(np.mean(margins))
