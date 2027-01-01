"""Loss functions: MSE and softmax cross-entropy (docs/01 §2)."""
from __future__ import annotations

from .engine import Value


def mse_loss(preds: list[Value], targets: list[float]) -> Value:
    """Mean squared error: L = (1/N) * sum (pred - target)^2."""
    total = Value(0.0)
    for p, y in zip(preds, targets):
        total = total + (p - y) ** 2
    return total * (1.0 / len(preds))


def cross_entropy(logits: list[Value], target: int) -> Value:
    """Softmax cross-entropy loss for one sample.

    ``loss = -log softmax(logits)[target]`` computed in a numerically stable
    way (subtract the max logit before exponentiating).
    """
    m = max(v.data for v in logits)
    exps = [(v - m).exp() for v in logits]
    z = exps[0]
    for e in exps[1:]:
        z = z + e
    probs = [e / z for e in exps]
    return -(probs[target].log())
