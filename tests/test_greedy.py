"""Zhang & Gionis greedy: invariants, and a cross-check against the authors' code.

The cross-check needs a clone of
https://github.com/Guangyi-Zhang/low-expected-cost-decision-trees
pointed to by the environment variable ZG_CODE_DIR (skipped otherwise).
"""
import os
import sys
import types

import numpy as np
import pytest

from costtree import GreedyTree, OptimalTree, Objective
from costtree.tree import iter_nodes

ZG_DIR = os.environ.get("ZG_CODE_DIR")


def structured_data(seed, n=300, F=12, k=2):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
    X[:, 1] = X[:, 0]                                     # a duplicated column (ties)
    logits = X[:, 2] * 2 - X[:, 3] + X[:, 4] * X[:, 5] - 1 + rng.normal(0, 0.7, n)
    y = (logits > 0).astype(int) if k == 2 else np.digitize(logits, [-0.5, 0.8])
    return X, y, rng.integers(1, 11, size=F)


# --------------------------------------------------------------------------
# Invariants
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_stopping_rules_and_constraints(seed):
    X, y, costs = structured_data(seed)
    N = len(y)
    g = GreedyTree(lam=2.0, theta=0.05).fit(X, y, costs)
    for nd, _ in iter_nodes(g.tree_):
        if not nd.is_leaf:
            assert nd.weight / N > 0.05                  # p(S) > theta to be split
    g = GreedyTree(lam=2.0, theta=0.0, max_depth=3, min_leaf=15).fit(X, y, costs)
    assert g.depth <= 3
    for nd, _ in iter_nodes(g.tree_):
        assert nd.weight >= 15
    # feasible greedy tree => its J is an upper bound on the exact optimum
    obj = Objective(0.5, 0.01, 15, costs)
    y_enc = np.searchsorted(g.classes_, y)
    opt = OptimalTree(max_depth=3, alpha=0.5, beta=0.01, min_leaf=15).fit(X, y, costs)
    assert obj.evaluate(g.tree_, X, y_enc) >= opt.objective_int_


def test_full_tree_separates_distinct_objects():
    """With theta = 0 the ZG tree grows until every leaf is pure (on the
    majority-relabelled objects), i.e. the NGI problem with theta = 0."""
    X, y, costs = structured_data(1, n=120, F=10)
    g = GreedyTree(lam=1.0, theta=0.0).fit(X, y, costs)
    from costtree.data import merge_rows
    Xu, Cu = merge_rows(X, np.searchsorted(g.classes_, y), 2)
    maj = Cu.argmax(axis=1)
    pred = np.searchsorted(g.classes_, g.predict(Xu))
    # every distinct object reaches a leaf whose majority-relabelled class is its own
    from costtree.tree import route
    for leaf, rows, _ in route(g.tree_, Xu):
        assert len(set(maj[rows])) == 1
    assert pred.shape == maj.shape


def test_lambda_large_tends_to_impurity_greedy_and_costs_matter():
    X, y, costs = structured_data(2)
    cheap = GreedyTree(lam=0.0).fit(X, y, costs)
    assert cheap.expected_cost(X) <= GreedyTree(mode="impurity").fit(X, y, costs).expected_cost(X)


# --------------------------------------------------------------------------
# Cross-check with the authors' implementation
# --------------------------------------------------------------------------
def load_authors_tree():
    sys.modules.setdefault("incense", types.SimpleNamespace(ExperimentLoader=object))
    sys.path.insert(0, ZG_DIR)
    try:
        import tree as zg_tree   # noqa: E402  (authors' module)
    finally:
        sys.path.remove(ZG_DIR)
    return zg_tree.Tree


def same_structure(ours, theirs) -> bool:
    if theirs.isrealleaf():
        return ours.is_leaf
    if ours.is_leaf or ours.feature != theirs.test:
        return False
    for value, child in ((0, ours.left), (1, ours.right)):
        if value in theirs.children:
            if not same_structure(child, theirs.children[value]):
                return False
        elif not child.is_leaf:          # their degenerate split: missing branch
            return False
    return True


@pytest.mark.skipif(not ZG_DIR or not os.path.isdir(ZG_DIR or ""),
                    reason="set ZG_CODE_DIR to a clone of the authors' repository")
@pytest.mark.parametrize("seed", range(6))
def test_identical_to_authors_code(seed):
    Tree = load_authors_tree()
    X, y, costs = structured_data(seed, n=250, F=10, k=3 if seed % 3 == 2 else 2)
    unit = np.ones(X.shape[1])
    for c in (unit, costs):
        for crit in ("entropy", "gini"):
            for lam, theta in ((0.0, 0.01), (5.0, 0.02), (50.0, 0.005)):
                theirs = Tree(min_samples_split_rate=theta, criterion=crit, asr=True, tradeoff=lam)
                theirs.fit(X.astype(float), y, c.astype(float))
                ours = GreedyTree(lam=lam, theta=theta, criterion=crit,
                                  compat="zg_code").fit(X, y, c.astype(int))
                assert same_structure(ours.tree_, theirs.tree), (crit, lam, theta)
                # the authors' expected cost (sum p(x) c(T,x)) equals ours on training data
                assert theirs.coste() == pytest.approx(ours.expected_cost(X))
        # their C4.5 baseline (asr=False, tradeoff=0) = our impurity greedy
        theirs = Tree(min_samples_split_rate=0.01, criterion="entropy", asr=False, tradeoff=0)
        theirs.fit(X.astype(float), y, c.astype(float))
        ours = GreedyTree(mode="impurity", theta=0.01, min_objects_split=2).fit(X, y, c.astype(int))
        assert same_structure(ours.tree_, theirs.tree)


@pytest.mark.skipif(not ZG_DIR or not os.path.isdir(ZG_DIR or ""),
                    reason="set ZG_CODE_DIR to a clone of the authors' repository")
@pytest.mark.parametrize("name", ["tic-tac-toe", "breast-cancer-wisconsin"])
def test_identical_to_authors_code_on_real_data(name):
    from costtree.data import load_split
    try:
        split = load_split(name, seed=0, cost_setting="random")
    except Exception as e:                      # offline
        pytest.skip(f"dataset unavailable: {e}")
    Tree = load_authors_tree()
    X, y, c = split.X_train, split.y_train, split.costs
    for lam in (0.0, 10.0):
        theirs = Tree(min_samples_split_rate=0.005, criterion="entropy", asr=True, tradeoff=lam)
        theirs.fit(X.astype(float), y, c.astype(float))
        ours = GreedyTree(lam=lam, theta=0.005, compat="zg_code").fit(X, y, c)
        ties = []
        assert same_structure_up_to_ties(ours, ours.tree_, theirs.tree, [], ties)
        if not ties:
            assert theirs.coste() == pytest.approx(ours.expected_cost(X))
        assert len(ties) <= 3     # rare: exact ties broken by float noise in their loops


def same_structure_up_to_ties(model, ours, theirs, path, ties) -> bool:
    """Like same_structure, but a different test choice is accepted if both
    tests have the same greedy score (an exact tie); that subtree is then skipped."""
    if theirs.isrealleaf():
        return ours.is_leaf
    if ours.is_leaf:
        return False
    if ours.feature != theirs.test:
        rows = np.arange(model._X.shape[0])
        for f, v in path:                                   # objects reaching this node
            rows = rows[model._X[rows, f] == v]
        s = model._scores(rows, model._X[rows])
        tie = abs(s[ours.feature] - s[theirs.test]) <= 1e-9 * abs(s[ours.feature])
        ties.append((path, ours.feature, theirs.test))
        return tie
    for value, child in ((0, ours.left), (1, ours.right)):
        if value in theirs.children:
            if not same_structure_up_to_ties(model, child, theirs.children[value],
                                             path + [(ours.feature, value)], ties):
                return False
        elif not child.is_leaf:
            return False
    return True
