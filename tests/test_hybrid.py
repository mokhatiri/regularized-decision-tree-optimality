"""Part 3: the hybrid never costs more than (1+eps) x the greedy tree (training data)."""
import numpy as np
import pytest

from costtree import GreedyTree, HybridTree
from costtree.tree import path_costs


def data(seed, n=400, F=12):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
    y = ((X[:, 0] & X[:, 1]) | (X[:, 2] ^ X[:, 3]) | (rng.random(n) < 0.15)).astype(int)
    return X, y, rng.integers(1, 11, size=F)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("eps", [0.0, 0.1, 1.0])
def test_expected_cost_guarantee(seed, eps):
    X, y, costs = data(seed)
    rng = np.random.default_rng(seed)
    params = dict(top_depth=int(rng.integers(0, 3)), alpha=float(rng.choice([0, 1])),
                  beta=float(rng.choice([0.0, 0.01, 0.1])), min_leaf=int(rng.choice([1, 5])),
                  lam=float(rng.choice([0.5, 5.0])), theta=0.01)
    greedy = GreedyTree(lam=params["lam"], theta=0.01).fit(X, y, costs)
    h = HybridTree(epsilon=eps, **params).fit(X, y, costs, greedy=greedy)
    assert h.expected_cost(X) <= (1 + eps) * greedy.expected_cost(X) + 1e-12
    # the sharper form: c(T_H) <= c(T_G) + eps * sum_j C(T_G(S_j)) / N
    extra = sum(r["C_greedy"] for r in h.replacements_ if r["accepted"])
    assert h.expected_cost(X) <= greedy.expected_cost(X) + eps * extra / len(y) + 1e-9
    for r in h.replacements_:
        if r["accepted"]:
            assert r["J_exact"] < r["J_greedy"]
            assert r["C_exact"] <= (1 + eps) * r["C_greedy"] + 1e-9
    # the greedy tree itself is not modified
    assert np.allclose(path_costs(greedy.tree_, X, costs).mean(), greedy.expected_cost(X))


def test_hybrid_replaces_when_beneficial():
    X, y, costs = data(0, n=800)
    h = HybridTree(top_depth=1, beta=0.05, epsilon=0.1, lam=1.0, theta=0.005).fit(X, y, costs)
    assert any(r["accepted"] for r in h.replacements_)
    assert h.expected_cost(X) < h.greedy_.expected_cost(X)
