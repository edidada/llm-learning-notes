"""Demo: train a tiny MLP on XOR with hand-written backprop.

Run: python -m llmlab_micrograd
"""
from __future__ import annotations

from .engine import Value
from .loss import mse_loss
from .nn import MLP


def train_xor(steps: int = 600, lr: float = 0.15, seed: int = 42) -> tuple[MLP, float, float]:
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [0.0, 1.0, 1.0, 0.0]

    mlp = MLP(2, [8, 1], seed=seed)
    first_loss = 0.0
    loss = Value(0.0)
    for step in range(steps):
        preds = [mlp([Value(v) for v in x])[0] for x in xs]
        loss = mse_loss(preds, ys)
        if step == 0:
            first_loss = loss.data
        mlp.zero_grad()
        loss.backward()
        for p in mlp.parameters():
            p.data -= lr * p.grad
    return mlp, first_loss, loss.data


def main() -> None:
    mlp, first, last = train_xor()
    print(f"[micrograd] XOR training loss: {first:.4f} -> {last:.4f}")
    for x in ([0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]):
        y = mlp([Value(v) for v in x])[0].data
        print(f"  x={x} -> y={y:.4f}")


if __name__ == "__main__":
    main()
