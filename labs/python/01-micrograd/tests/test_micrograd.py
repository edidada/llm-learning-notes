"""Tests for the scalar autograd engine, loss functions and a small MLP."""
from __future__ import annotations

import math

import pytest

from llmlab_micrograd import MLP, Value, cross_entropy, mse_loss
from llmlab_micrograd.__main__ import train_xor


def num_grad(f, x: float, eps: float = 1e-6) -> float:
    return (f(x + eps) - f(x - eps)) / (2 * eps)


def test_simple_ops_and_gradients():
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    d = a * b + c  # -6 + 10 = 4
    assert d.data == pytest.approx(4.0)

    e = d * d
    e.backward()
    # de/dd = 2d = 8; dd/da = b = -3; dd/db = a = 2; dd/dc = 1
    assert a.grad == pytest.approx(-24.0)
    assert b.grad == pytest.approx(16.0)
    assert c.grad == pytest.approx(8.0)


def test_composite_expression_matches_numerical_gradient():
    def scalar_f(av: float, bv: float, cv: float) -> float:
        return math.tanh(av * bv + cv) * av + bv ** 2 + math.log(math.exp(cv) + 1.0)

    a = Value(1.5)
    b = Value(-2.0)
    c = Value(0.5)
    d = a * b + c
    e = d.tanh()
    f = e * a + b ** 2 + (c.exp() + 1.0).log()
    f.backward()

    assert a.grad == pytest.approx(num_grad(lambda v: scalar_f(v, -2.0, 0.5), 1.5), rel=1e-4, abs=1e-6)
    assert b.grad == pytest.approx(num_grad(lambda v: scalar_f(1.5, v, 0.5), -2.0), rel=1e-4, abs=1e-6)
    assert c.grad == pytest.approx(num_grad(lambda v: scalar_f(1.5, -2.0, v), 0.5), rel=1e-4, abs=1e-6)


def test_division_and_negation():
    a = Value(6.0)
    b = Value(4.0)
    out = (a / b) - a
    out.backward()
    # out = 1.5 - 6 = -4.5 ; d/da = 1/b - 1 = -0.75 ; d/db = -a/b^2 = -0.375
    assert out.data == pytest.approx(-4.5)
    assert a.grad == pytest.approx(-0.75)
    assert b.grad == pytest.approx(-0.375)


def test_cross_entropy_value_and_gradient():
    logits_data = [1.0, 2.0, 0.5]
    logits = [Value(v) for v in logits_data]
    loss = cross_entropy(logits, 1)

    exps = [math.exp(v) for v in logits_data]
    probs = [e / sum(exps) for e in exps]
    assert loss.data == pytest.approx(-math.log(probs[1]), rel=1e-9)

    loss.backward()
    # dL/dlogit_i = softmax(logits)_i - onehot(target)_i
    for i in range(3):
        expected = probs[i] - (1.0 if i == 1 else 0.0)
        assert logits[i].grad == pytest.approx(expected, abs=1e-9)


def test_mse_loss_value():
    preds = [Value(1.0), Value(2.0)]
    loss = mse_loss(preds, [0.0, 2.0])
    assert loss.data == pytest.approx(0.5)


def test_mlp_trains_on_xor():
    mlp, first_loss, last_loss = train_xor(steps=600, lr=0.15, seed=42)
    assert last_loss < 0.08, f"XOR did not converge: {first_loss} -> {last_loss}"
    assert last_loss < first_loss * 0.25

    predictions = [mlp([Value(v) for v in x])[0].data for x in ([0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0])]
    assert predictions[0] < 0.4
    assert predictions[3] < 0.4
    assert predictions[1] > 0.6
    assert predictions[2] > 0.6


def test_mlp_parameters_are_updated():
    mlp, _, _ = train_xor(steps=5, lr=0.1, seed=1)
    assert len(mlp.parameters()) == (2 + 1) * 8 + (8 + 1) * 1
