"""llmlab_tinygpt: minimal GPT-style transformer in pure NumPy.

Demonstrates docs/01 §6-7 (softmax / sampling / sequence modeling) and
docs/02 (KV cache, GQA, RoPE, context window).
"""

from .model import GPT, CausalSelfAttention, GPTConfig, KVCache, apply_rope, rms_norm
from .sampling import generate, sample_token, softmax

__all__ = [
    "GPT",
    "GPTConfig",
    "KVCache",
    "CausalSelfAttention",
    "rms_norm",
    "apply_rope",
    "softmax",
    "sample_token",
    "generate",
]
