"""Mixture-of-Experts routing primitives (NumPy only).

2025-2026 industry reference points:
- DeepSeek-V3 (2024-12) technical report §2.1.2: DeepSeekMoE with *fine-grained*
  experts + *shared* experts, sigmoid affinity gate, and **auxiliary-loss-free**
  load balancing (a per-expert bias b_i updated by sign(load_i - target)).
- DeepSeek-V3 "node-limited routing": each token first picks its top-k_r expert
  groups (by max affinity), then top-k experts inside those groups, which bounds
  cross-node all-to-all traffic in EP (expert parallel) serving.
- Mixtral / Qwen / gpt-oss style gating: softmax over router logits, keep top-k,
  renormalise the selected weights.
"""
from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def topk_gate(logits: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Softmax over all experts, keep top-k, renormalise the kept weights.

    logits: (T, E) -> weights (T, k) (rows sum to 1), indices (T, k) (descending).
    Ties are broken by smaller expert index (stable argsort).
    """
    probs = softmax(logits, axis=-1)
    idx = np.argsort(-probs, axis=-1, kind="stable")[:, :k]
    w = np.take_along_axis(probs, idx, axis=-1)
    w = w / np.sum(w, axis=-1, keepdims=True)
    return w, idx


def group_limited_topk(
    scores: np.ndarray, k: int, num_groups: int, topk_groups: int
) -> tuple[np.ndarray, np.ndarray]:
    """DeepSeek-V3 node-limited routing.

    scores: (T, E) affinity used for *selection* (may already include the balance bias).
    Experts are split into `num_groups` contiguous groups of equal size E/num_groups.
    Each token: score of group g = max score among its experts; keep the top
    `topk_groups` groups; discard all experts outside them (-inf); then take top-k.

    Returns (idx (T, k), allowed_mask (T, E) bool).
    """
    T, E = scores.shape
    if E % num_groups != 0:
        raise ValueError("num_experts must be divisible by num_groups")
    if topk_groups * (E // num_groups) < k:
        raise ValueError("topk_groups * experts_per_group must be >= k")
    per_group = E // num_groups
    grouped = scores.reshape(T, num_groups, per_group)
    group_scores = grouped.max(axis=-1)                                  # (T, G)
    keep_groups = np.argsort(-group_scores, axis=-1, kind="stable")[:, :topk_groups]
    allowed = np.zeros((T, num_groups), dtype=bool)
    np.put_along_axis(allowed, keep_groups, True, axis=-1)               # (T, G)
    allowed_experts = np.repeat(allowed, per_group, axis=-1)             # (T, E)
    masked = np.where(allowed_experts, scores, -np.inf)
    idx = np.argsort(-masked, axis=-1, kind="stable")[:, :k]
    return idx, allowed_experts


class BiasBalancer:
    """Auxiliary-loss-free load balancing (Wang et al. 2024; DeepSeek-V3 §2.1.2).

    Keep a per-expert bias b (starts at 0). Routing uses `affinity + b` for the
    top-k *selection* only; the gate weights are computed from the raw affinity,
    so the bias never changes the model output directly.  After each step:

        b_i <- b_i + gamma * sign(target - load_i)      (target = tokens * k / E)
    """

    def __init__(self, num_experts: int, gamma: float = 0.01):
        self.num_experts = num_experts
        self.gamma = gamma
        self.bias = np.zeros(num_experts, dtype=np.float64)

    def update(self, load_counts: np.ndarray, tokens: int, k: int) -> np.ndarray:
        load_counts = np.asarray(load_counts, dtype=np.float64)
        target = tokens * k / self.num_experts
        # overloaded -> lower bias, underloaded -> raise bias
        self.bias += self.gamma * np.sign(target - load_counts)
        return self.bias

    @staticmethod
    def max_load_fraction(load_counts: np.ndarray, tokens: int) -> float:
        """Largest share of tokens/assignments routed to one expert (ideal = k/E)."""
        return float(np.max(load_counts) / max(tokens, 1))


class MoELayer:
    """A toy DeepSeekMoE layer: fine-grained routed experts + shared experts."""

    def __init__(
        self,
        d_model: int = 16,
        d_ff: int = 8,
        num_experts: int = 8,
        top_k: int = 2,
        shared_experts: int = 1,
        use_bias: bool = True,
        gamma: float = 0.01,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        self.d_model, self.d_ff = d_model, d_ff
        self.num_experts, self.top_k = num_experts, top_k
        self.w_gate = rng.normal(0.0, 0.2, size=(d_model, num_experts))
        self.w1 = rng.normal(0.0, 0.2, size=(num_experts, d_model, d_ff))
        self.w2 = rng.normal(0.0, 0.2, size=(num_experts, d_ff, d_model))
        self.shared = [
            (rng.normal(0.0, 0.2, size=(d_model, d_ff)), rng.normal(0.0, 0.2, size=(d_ff, d_model)))
            for _ in range(shared_experts)
        ]
        self.balancer = BiasBalancer(num_experts, gamma=gamma) if use_bias else None

    def _expert(self, e: int, x: np.ndarray) -> np.ndarray:
        return silu(x @ self.w1[e]) @ self.w2[e]

    def forward(self, x: np.ndarray, learn_balance: bool = False) -> dict:
        """x: (T, d_model) -> output (T, d_model) + routing info."""
        T = x.shape[0]
        logits = x @ self.w_gate                                   # (T, E)
        selection = logits + (self.balancer.bias if self.balancer is not None else 0.0)
        probs = softmax(logits, axis=-1)
        idx = np.argsort(-selection, axis=-1, kind="stable")[:, : self.top_k]
        weights = np.take_along_axis(probs, idx, axis=-1)
        weights = weights / np.sum(weights, axis=-1, keepdims=True)  # (T, k)

        out = np.zeros((T, self.d_model), dtype=x.dtype)
        for t in range(T):
            for j in range(self.top_k):
                out[t] += weights[t, j] * self._expert(int(idx[t, j]), x[t : t + 1])[0]
        for sw1, sw2 in self.shared:
            out += silu(x @ sw1) @ sw2
        load = np.bincount(idx.ravel(), minlength=self.num_experts)
        if learn_balance and self.balancer is not None:
            self.balancer.update(load, tokens=T, k=self.top_k)
        return {"output": out, "idx": idx, "weights": weights, "load": load}
