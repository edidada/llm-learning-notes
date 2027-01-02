"""llmlab_moe: MoE routing (top-k softmax gate, DeepSeek-style group-limited routing,
auxiliary-loss-free bias balancing, fine-grained + shared experts). NumPy only."""

from .moe import BiasBalancer, MoELayer, group_limited_topk, silu, softmax, topk_gate

__all__ = ["softmax", "silu", "topk_gate", "group_limited_topk", "BiasBalancer", "MoELayer"]
