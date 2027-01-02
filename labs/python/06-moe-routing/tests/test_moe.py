"""Tests for MoE routing primitives (NumPy only)."""
from __future__ import annotations

import numpy as np
import pytest

from llmlab_moe import BiasBalancer, MoELayer, group_limited_topk, silu, softmax, topk_gate


def test_topk_gate_weights_and_order():
    logits = np.array([[2.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
    w, idx = topk_gate(logits, k=2)
    assert idx.shape == (2, 2) and w.shape == (2, 2)
    assert np.allclose(w.sum(axis=-1), 1.0)
    assert idx[0].tolist() == [0, 1]
    # all-equal logits: stable sort keeps the smaller expert indices first
    assert idx[1].tolist() == [0, 1]
    # weights are the renormalised softmax probabilities of the selected experts
    p = softmax(logits[0])
    assert np.allclose(w[0], p[[0, 1]] / p[[0, 1]].sum())
    assert w[0, 0] > w[0, 1]


def test_group_limited_topk_restricts_to_top_groups():
    # 8 experts, 4 groups of 2
    scores = np.array(
        [
            [5.0, 0.0, 3.0, 3.0, 4.0, 1.0, 0.0, 0.0],  # group max: 5,3,4,0 -> keep group 0 only
            [0.1, 0.2, 1.0, 1.1, 0.0, 0.0, 2.0, 2.1],  # group max: 0.2,1.1,0,2.1 -> keep groups 3,1
        ]
    )
    idx, allowed = group_limited_topk(scores, k=2, num_groups=4, topk_groups=1)
    assert idx[0].tolist() == [0, 1]
    assert allowed[0].tolist() == [True, True, False, False, False, False, False, False]

    idx, allowed = group_limited_topk(scores, k=2, num_groups=4, topk_groups=2)
    # row 1 keeps groups 3 (experts 6,7) and 1 (experts 2,3) -> top2 = 7, 6
    assert set(idx[1].tolist()) == {6, 7}
    # every selected expert lies inside an allowed group
    assert np.all(np.take_along_axis(allowed, idx, axis=-1))
    # number of allowed groups per token is exactly topk_groups
    groups_allowed = allowed.reshape(2, 4, 2).all(axis=-1).sum(axis=-1)
    assert np.all(groups_allowed == 2)


def test_group_limited_topk_validation():
    with pytest.raises(ValueError):
        group_limited_topk(np.zeros((1, 8)), k=4, num_groups=4, topk_groups=1)  # 1*2 < 4
    with pytest.raises(ValueError):
        group_limited_topk(np.zeros((1, 7)), k=2, num_groups=4, topk_groups=2)


def test_moe_forward_matches_manual_combination():
    rng = np.random.default_rng(1)
    layer = MoELayer(d_model=8, d_ff=4, num_experts=6, top_k=2, shared_experts=1, seed=3)
    x = rng.normal(size=(5, 8))
    res = layer.forward(x)
    out, idx, w = res["output"], res["idx"], res["weights"]

    manual = np.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(2):
            e = int(idx[t, j])
            manual[t] += w[t, j] * (silu(x[t : t + 1] @ layer.w1[e]) @ layer.w2[e])[0]
    sw1, sw2 = layer.shared[0]
    manual += silu(x @ sw1) @ sw2
    assert np.allclose(out, manual, atol=1e-12)
    assert np.allclose(w.sum(axis=-1), 1.0)
    assert int(res["load"].sum()) == x.shape[0] * 2


def test_bias_balancer_update_signs():
    b = BiasBalancer(num_experts=4, gamma=0.1)
    loads = np.array([10, 2, 2, 2])           # tokens=16, k=2 -> target = 8
    b.update(loads, tokens=16, k=2)
    assert np.allclose(b.bias, [-0.1, 0.1, 0.1, 0.1])
    b.update(np.array([4, 4, 4, 4]), tokens=16, k=1)   # target = 4 -> sign(0) = 0
    assert np.allclose(b.bias, [-0.1, 0.1, 0.1, 0.1])


def test_bias_balancing_flattens_skewed_load():
    rng = np.random.default_rng(0)
    E, k, T = 8, 2, 64
    balancer = BiasBalancer(num_experts=E, gamma=0.01)

    def step(learn: bool):
        logits = rng.normal(0.0, 0.3, size=(T, E))
        logits[:, 0] += 1.2                                     # router prefers expert 0
        sel = logits + balancer.bias
        idx = np.argsort(-sel, axis=-1, kind="stable")[:, :k]
        load = np.bincount(idx.ravel(), minlength=E)
        if learn:
            balancer.update(load, tokens=T, k=k)
        return load

    before = step(learn=False)
    # without learning, load stays skewed
    assert BiasBalancer.max_load_fraction(before, T) > 0.6
    for _ in range(400):
        step(learn=True)
    after = step(learn=False)
    assert BiasBalancer.max_load_fraction(after, T) < BiasBalancer.max_load_fraction(before, T) * 0.6
    assert after.std() < before.std() * 0.6
    # ideal max fraction is k/E = 0.25; after balancing it should be close to uniform
    assert BiasBalancer.max_load_fraction(after, T) < 0.45


def test_bias_only_changes_selection_not_gate_weights():
    layer = MoELayer(d_model=8, d_ff=4, num_experts=4, top_k=1, shared_experts=0, seed=0)
    x = np.ones((3, 8))
    base = layer.forward(x)
    layer.balancer.bias[2] = 10.0                               # force expert 2 to be picked
    forced = layer.forward(x)
    assert np.all(forced["idx"] == 2)
    assert np.allclose(forced["weights"], 1.0)                  # top-1 weight always normalises to 1
    assert not np.allclose(base["idx"], forced["idx"]) or base["idx"][0, 0] == 2
