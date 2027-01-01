"""Deterministic hashing embedder (stand-in for a neural embedding model).

Production RAG uses models like BGE / text-embedding-3 producing dense vectors.
Here we use the feature-hashing trick (md5 -> bucket + sign) so the demo has
zero dependencies while keeping the same interface: ``embed(text) -> vector``.
"""
from __future__ import annotations

import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens + single CJK characters (good enough for demos)."""
    return _TOKEN_RE.findall(text.lower())


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            h = int.from_bytes(digest[:8], "little")
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec
