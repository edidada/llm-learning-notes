"""Demo: routing stats + how bias-only balancing flattens a skewed expert load."""
from __future__ import annotations

import numpy as np

from .moe import BiasBalancer, MoELayer, group_limited_topk, topk_gate


def skewed_router_logits(rng: np.random.Generator, tokens: int = 64, experts: int = 8) -> np.ndarray:
    """A router whose logits favour expert 0 (classic rich-get-richer collapse)."""
    logits = rng.normal(0.0, 0.3, size=(tokens, experts))
    logits[:, 0] += 1.2
    return logits


def balance_demo(tokens: int = 64, experts: int = 8, k: int = 2, steps: int = 400, gamma: float = 0.01, seed: int = 0):
    rng = np.random.default_rng(seed)
    balancer = BiasBalancer(experts, gamma=gamma)
    loads_before = None
    for s in range(steps + 1):
        logits = skewed_router_logits(rng, tokens, experts)
        sel = logits + balancer.bias
        idx = np.argsort(-sel, axis=-1, kind="stable")[:, :k]
        load = np.bincount(idx.ravel(), minlength=experts)
        if s == 0:
            loads_before = load.copy()
        if s < steps:
            balancer.update(load, tokens=tokens, k=k)
    return loads_before, load, balancer.bias


def main() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 16))
    layer = MoELayer(d_model=16, d_ff=8, num_experts=8, top_k=2, shared_experts=1, seed=0)
    out = layer.forward(x, learn_balance=True)
    print(f"[moe] tokens=6 experts=8 top_k=2 -> idx={out['idx'].tolist()} load={out['load'].tolist()}")

    logits = rng.normal(size=(4, 16))
    idx, allowed = group_limited_topk(logits, k=4, num_groups=4, topk_groups=2)
    print(f"[moe] group-limited top4 (16 experts, 4 groups, top2 groups): idx={idx.tolist()}")

    before, after, bias = balance_demo()
    print(
        f"[moe] aux-loss-free balancing load: before={before.tolist()} max_frac={BiasBalancer.max_load_fraction(before, 64):.3f}"
        f" -> after={after.tolist()} max_frac={BiasBalancer.max_load_fraction(after, 64):.3f}"
    )
    print(f"[moe] bias (gamma=0.01): {np.round(bias, 2).tolist()}")

    w, i = topk_gate(rng.normal(size=(2, 8)), 2)
    print(f"[moe] topk_gate weights sum={w.sum(axis=-1).round(6).tolist()} idx={i.tolist()}")


if __name__ == "__main__":
    main()
