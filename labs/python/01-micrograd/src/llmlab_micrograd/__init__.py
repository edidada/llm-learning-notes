"""llmlab_micrograd: a tiny scalar autograd engine built from scratch.

Maps to docs/01-llm-foundations.md: gradient descent & backpropagation.
"""

from .engine import Value
from .loss import cross_entropy, mse_loss
from .nn import MLP, Layer, Neuron

__all__ = ["Value", "MLP", "Layer", "Neuron", "mse_loss", "cross_entropy"]
