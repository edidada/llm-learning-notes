"""LoRA (Low-Rank Adaptation) implemented from scratch on a linear layer.

Base weight W (out_features, in_features) is FROZEN. We train only
A (r, in_features) and B (out_features, r):

    y = x W^T + (alpha / r) * (x A^T) B^T
    W_eff = W + (alpha / r) * B A        # merge for deployment

B is initialized to zeros, so at step 0 the adapter is a no-op.
"""
from __future__ import annotations

import numpy as np


class LoRALinear:
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: float = 16.0,
        rng: np.random.Generator | None = None,
    ):
        if r <= 0:
            raise ValueError("r must be > 0")
        rng = rng or np.random.default_rng(0)
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # Frozen base weight, PyTorch-style layout (out, in)
        self.weight = rng.normal(0.0, 0.02, (out_features, in_features)).astype(np.float32)
        # Trainable low-rank factors
        self.A = rng.normal(0.0, 1.0 / np.sqrt(in_features), (r, in_features)).astype(np.float32)
        self.B = np.zeros((out_features, r), dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        base = x @ self.weight.T
        delta = (x @ self.A.T) @ self.B.T
        return base + self.scaling * delta

    def merged_weight(self) -> np.ndarray:
        """Fold the adapter into the base weight (zero inference overhead)."""
        return self.weight + self.scaling * (self.B @ self.A)

    @property
    def trainable_params(self) -> list[np.ndarray]:
        return [self.A, self.B]

    @property
    def num_trainable(self) -> int:
        return self.A.size + self.B.size

    @property
    def num_total(self) -> int:
        return self.weight.size + self.num_trainable

    @property
    def trainable_ratio(self) -> float:
        return self.num_trainable / self.num_total
