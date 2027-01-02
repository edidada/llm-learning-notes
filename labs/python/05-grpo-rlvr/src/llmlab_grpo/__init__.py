"""llmlab_grpo: GRPO + RLVR from scratch (NumPy).

Maps to docs/02-modern-llm-engineering.md §A (post-training) and docs/06-2026-sota-labs.md §1.
"""

from .env import ModAddEnv
from .grpo import grpo_context_loss_grad, group_relative_advantage, k3_kl, log_softmax, softmax
from .train import greedy_action_entropy, train_grpo

__all__ = [
    "ModAddEnv",
    "log_softmax",
    "softmax",
    "group_relative_advantage",
    "k3_kl",
    "grpo_context_loss_grad",
    "train_grpo",
    "greedy_action_entropy",
]
