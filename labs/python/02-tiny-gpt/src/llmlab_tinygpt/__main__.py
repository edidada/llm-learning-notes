"""Demo: build a tiny GPT, verify KV cache equivalence, sample some tokens."""
from __future__ import annotations

import numpy as np

from .model import GPT, GPTConfig, KVCache
from .sampling import generate


def main() -> None:
    cfg = GPTConfig(vocab_size=32, d_model=16, n_head=2, n_kv_head=1, n_layer=2, d_ff=32, max_seq_len=24)
    model = GPT(cfg, seed=7)

    prompt = [1, 2, 3, 4, 5]

    # 1) full forward vs token-by-token cache
    full_logits = model.forward(prompt)
    cache = KVCache(cfg)
    step_logits = []
    for tok in prompt:
        step_logits.append(model.forward([tok], cache=cache)[0])
    max_diff = float(np.max(np.abs(full_logits - np.stack(step_logits))))
    print(f"[tiny-gpt] full-vs-cached max abs diff: {max_diff:.2e}")

    # 2) generation with and without cache must match (same rng seed)
    out_cached = generate(model, prompt, 8, temperature=0.8, top_k=8, seed=11, use_cache=True)
    out_nocache = generate(model, prompt, 8, temperature=0.8, top_k=8, seed=11, use_cache=False)
    print(f"[tiny-gpt] cached={out_cached}")
    print(f"[tiny-gpt] nocache={out_nocache} identical={out_cached == out_nocache}")


if __name__ == "__main__":
    main()
