"""llmlab_loradpo: LoRA adapter math + DPO loss from scratch (NumPy).

Maps to docs/02-modern-llm-engineering.md §A.3 (RLHF/DPO) and §A.4 (LoRA).
"""

from .dpo import dpo_grad_logits, dpo_pair_loss, log_softmax, sigmoid
from .lora import LoRALinear
from .train import train_dpo

__all__ = [
    "LoRALinear",
    "log_softmax",
    "sigmoid",
    "dpo_pair_loss",
    "dpo_grad_logits",
    "train_dpo",
]
