"""Demo: GRPO/RLVR on modular addition with one-token answers."""
from __future__ import annotations

import numpy as np

from .train import greedy_action_entropy, train_grpo


def main() -> None:
    out = train_grpo(digits=10, steps=300, group=8, lr=1.0, seed=0)
    h = out["loss_history"]
    print(f"[grpo] task: (a+b) mod 10 answered with one token, reward = exact match")
    print(f"[grpo] greedy accuracy: {out['acc_before']:.2%} -> {out['acc_after']:.2%}")
    print(f"[grpo] loss: {h[0]:.4f} -> {h[-1]:.4f}   clip_frac_mean={out['clip_frac_mean']:.4f}")
    print(f"[grpo] policy entropy: {greedy_action_entropy(out['logits']):.4f} nats (uniform would be {np.log(10):.4f})")
    print(f"[grpo] last step stats: {out['last_stats']}")


if __name__ == "__main__":
    main()
