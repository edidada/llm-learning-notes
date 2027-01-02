"""A tiny verifiable-reward (RLVR) task: modular addition answered with one token.

Contexts are pairs (a, b) with a, b in [0, digits); the policy must emit the single
token `(a + b) mod digits`.  Reward = 1 if the sampled token equals the answer, else 0.
There is no learned reward model: the reward is a checker, which is exactly how
DeepSeek-R1 style RLVR works (math / code / exact-match verifiers).
"""
from __future__ import annotations

import numpy as np


class ModAddEnv:
    def __init__(self, digits: int = 10):
        self.digits = digits
        self.vocab = digits
        self.num_contexts = digits * digits
        self.targets = np.array(
            [(a + b) % digits for a in range(digits) for b in range(digits)], dtype=np.int64
        )

    def sample(self, rng: np.random.Generator, group: int, batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample `batch` contexts and `group` completions per context.

        Returns (ctx_ids (B,), token_ids (B, G), rewards (B, G)).
        """
        ctx_ids = rng.choice(self.num_contexts, size=batch, replace=False)
        target = self.targets[ctx_ids][:, None]  # (B, 1)
        token_ids = rng.integers(0, self.vocab, size=(batch, group))
        rewards = (token_ids == target).astype(np.float64)
        return ctx_ids, token_ids, rewards

    def accuracy(self, logits: np.ndarray) -> float:
        """Greedy accuracy of a (num_contexts, vocab) logits table."""
        return float((logits.argmax(axis=-1) == self.targets).mean())
