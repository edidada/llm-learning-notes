"""Demo: LoRA parameter ratio + DPO training on a toy preference task."""
from __future__ import annotations

import numpy as np

from .lora import LoRALinear
from .train import make_preference_pairs, mean_margin, train_dpo


def main() -> None:
    lora = LoRALinear(512, 512, r=8, alpha=16.0, rng=np.random.default_rng(0))
    print(
        f"[lora] trainable={lora.num_trainable} total={lora.num_total} "
        f"ratio={lora.trainable_ratio:.2%}"
    )

    ref = np.array([0.5, -0.5, 0.3, 0.0])
    theta, losses = train_dpo(ref_logits=ref, steps=300, lr=0.5, beta=0.1)
    pairs = make_preference_pairs()
    print(f"[dpo] loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"[dpo] mean margin: {mean_margin(ref, ref, pairs):.4f} -> {mean_margin(theta, ref, pairs):.4f}")
    print(f"[dpo] theta: {np.round(theta, 3)}")


if __name__ == "__main__":
    main()
