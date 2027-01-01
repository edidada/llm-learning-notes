"""Decoding utilities: temperature, top-k, top-p (nucleus) sampling (docs/01 §6)."""
from __future__ import annotations

import numpy as np

from .model import GPT, KVCache


def softmax(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> np.ndarray:
    """Return a probability vector after temperature/top-k/top-p filtering."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    logits = logits / temperature

    if top_k is not None:
        k = int(min(max(top_k, 1), logits.shape[0]))
        kth = np.sort(logits)[-k]
        logits = np.where(logits < kth, -np.inf, logits)

    probs = np.exp(logits - np.max(logits))
    probs = probs / probs.sum()

    if top_p is not None:
        if not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if top_p < 1.0:
            order = np.argsort(probs)[::-1]
            sorted_probs = probs[order]
            prev_cum = np.cumsum(sorted_probs) - sorted_probs
            keep_sorted = prev_cum < top_p  # smallest prefix whose cumulative prob >= top_p
            keep = np.zeros(probs.shape[0], dtype=bool)
            keep[order[keep_sorted]] = True
            probs = np.where(keep, probs, 0.0)
            probs = probs / probs.sum()
    return probs


def sample_token(probs: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(probs.shape[0], p=probs))


def generate(
    model: GPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int = 0,
    use_cache: bool = True,
) -> list[int]:
    """Autoregressive generation; with ``use_cache`` each step feeds one token."""
    rng = np.random.default_rng(seed)
    ids = [int(i) for i in prompt_ids]
    out: list[int] = []
    cache = KVCache(model.cfg) if use_cache else None

    if use_cache:
        logits = model.forward(ids, cache=cache)[-1]
    else:
        logits = model.forward(ids)[-1]

    for _ in range(max_new_tokens):
        probs = softmax(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        nxt = sample_token(probs, rng)
        out.append(nxt)
        ids.append(nxt)
        if use_cache:
            logits = model.forward([nxt], cache=cache)[-1]
        else:
            if len(ids) > model.cfg.max_seq_len:
                ids = ids[-model.cfg.max_seq_len:]  # sliding window fallback
            logits = model.forward(ids)[-1]
    return out
