"""Attribute-level costs: each original attribute is paid once per path.

The exact solver (paid-attribute set in the cache key), the evaluator, the
pruning and the greedy cost term are checked against brute force
(tests/bruteforce.py, which counts each path's distinct attributes directly)
and against the per-test objective in the cases where both must agree.
"""
import itertools

import numpy as np
import pandas as pd
import pytest

from bruteforce import brute_force_optimum
from costtree import GreedyTree, HybridTree, Objective, OptimalTree
from costtree.data import attribute_index, make_attribute_costs
from costtree.depth2 import NUMBA_AVAILABLE
from costtree.tree import Node, path_costs, tree_depth

ALPHAS = [0.0, 0.5, 2.0]
BETAS = [0.0, 0.05, 0.3]
MIN_LEAFS = [1, 2, 3]

VARIANTS = [
    dict(use_depth2=False, use_bounds=False, use_similarity_lb=False),   # plain DP
    dict(use_depth2=True, use_bounds=False, use_similarity_lb=False),
    dict(use_depth2=False, use_bounds=True, use_similarity_lb=False),
    dict(use_depth2=False, use_bounds=True, use_similarity_lb=True),
    dict(use_depth2=True, use_bounds=True, use_similarity_lb=True),      # default
    dict(warm_start=True),
]
BACKENDS = [False, True] if NUMBA_AVAILABLE else [False]


def one_hot_instance(rng, n, sizes):
    """Rows of categorical attributes, one-hot encoded (bins of an attribute
    are mutually exclusive, like the real binarisation)."""
    blocks, attrs = [], []
    for a, k in enumerate(sizes):
        v = rng.integers(0, k, size=n)
        if k == 2:                                   # binary column: one test
            blocks.append((v == 1)[:, None])
            attrs.append(a)
        else:
            blocks.append(np.eye(k, dtype=bool)[v])
            attrs += [a] * k
    return np.hstack(blocks).astype(np.uint8), np.array(attrs)


def random_instance(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 13))
    if seed % 2:                                     # structured one-hot data
        sizes = list(rng.integers(2, 4, size=int(rng.integers(1, 3))))
        X, attributes = one_hot_instance(rng, n, sizes)
    else:                                            # arbitrary bits, random grouping
        F = int(rng.integers(2, 6))
        X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
        attributes = rng.integers(0, max(1, F - 1), size=F)
    k = 3 if seed % 7 == 0 else 2
    y = rng.integers(0, k, size=n)
    per_attr = rng.integers(1, 11, size=attributes.max() + 1) if seed % 3 else \
        np.ones(attributes.max() + 1, dtype=np.int64)
    costs = per_attr[attributes]
    depth = int(rng.integers(1, 4))
    params = dict(alpha=float(rng.choice(ALPHAS)), beta=float(rng.choice(BETAS)),
                  min_leaf=int(rng.choice(MIN_LEAFS)))
    return X, y, costs, attributes, depth, params


def shape(node):
    if node.is_leaf:
        return tuple(int(c) for c in node.counts)
    return (node.feature, shape(node.left), shape(node.right))


# ----------------------------------------------------------------------
# Exactness of the solver
# ----------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(150))
def test_dp_matches_brute_force(seed):
    X, y, costs, attributes, depth, params = random_instance(seed)
    obj = Objective(params["alpha"], params["beta"], params["min_leaf"], costs, attributes)
    y_enc = np.unique(y, return_inverse=True)[1]
    expected = brute_force_optimum(X, y_enc, depth, obj)
    for variant, nb in itertools.product(VARIANTS, BACKENDS):
        m = OptimalTree(max_depth=depth, use_numba=nb, **params, **variant).fit(
            X, y, costs, attributes=attributes)
        assert obj.evaluate(m.tree_, X, y_enc) == m.objective_int_
        assert tree_depth(m.tree_) <= depth
        assert m.objective_int_ == expected, (variant, nb, params, depth)


def test_paid_set_changes_the_optimum():
    """A case where the per-test and the attribute optimum differ: the class
    is "level in {1, 2}" of a 4-level attribute, which takes two bins of it."""
    lv = np.repeat(np.arange(4), 4)                       # 16 rows
    X = np.zeros((16, 5), dtype=np.uint8)
    X[np.arange(16), lv] = 1                              # tests 0..3: attribute 0
    X[:, 4] = np.tile([0, 1], 8)                          # test 4: attribute 1 (noise)
    y = np.isin(lv, [1, 2]).astype(int)
    attributes = np.array([0, 0, 0, 0, 1])
    costs = np.array([5, 5, 5, 5, 1])
    obj_t = Objective(0.0, 0.01, 1, costs)
    obj_a = Objective(0.0, 0.01, 1, costs, attributes)
    for d in (1, 2, 3):
        per_test = OptimalTree(max_depth=d, beta=0.01).fit(X, y, costs)
        per_attr = OptimalTree(max_depth=d, beta=0.01).fit(X, y, costs, attributes=attributes)
        assert per_test.objective_int_ == brute_force_optimum(X, y, d, obj_t)
        assert per_attr.objective_int_ == brute_force_optimum(X, y, d, obj_a)
        assert per_attr.objective_int_ <= per_test.objective_int_
        if d >= 2:
            # perfect tree with two bins of attribute 0: every row pays 5 once
            # (per test: 16 rows pay the first bin, 12 the second -> 0.01*140)
            assert per_attr.objective_ == pytest.approx(0.8)
            assert per_test.objective_ == pytest.approx(1.4)
            assert per_attr.expected_cost(X) == 5.0


def duplicated_bin_instance(seed):
    """Two 3-level attributes where a bin of B duplicates a bin of A: the same
    row set is then reached with paid set {A} and with {B}, and its optimum
    differs.  A cache keyed on (rows, depth) only gets these wrong (checked:
    14 of the 200 seeds below fail with the paid set left out of the key)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 14))
    A = np.eye(3, dtype=np.uint8)[rng.integers(0, 3, size=n)]
    B = np.eye(3, dtype=np.uint8)[rng.integers(0, 3, size=n)]
    B[:, 0] = A[:, 0]
    X = np.hstack([B, A])
    attributes = np.array([0, 0, 0, 1, 1, 1])
    costs = np.repeat(rng.integers(1, 11, size=2), 3)
    return X, rng.integers(0, 2, size=n), costs, attributes


@pytest.mark.parametrize("seed", range(200))
def test_cache_key_needs_paid_set(seed):
    X, y, costs, attributes = duplicated_bin_instance(seed)
    for d in (2, 3):
        obj = Objective(0.0, 0.05, 1, costs, attributes)
        expected = brute_force_optimum(X, y, d, obj)
        for variant in (VARIANTS[0], VARIANTS[4]):
            m = OptimalTree(max_depth=d, beta=0.05, **variant).fit(X, y, costs, attributes=attributes)
            assert m.objective_int_ == expected


@pytest.mark.parametrize("seed", range(40))
def test_singleton_attributes_equal_per_test(seed):
    """Every attribute a single test: same J and same tree as per-test costs."""
    rng = np.random.default_rng(500 + seed)
    n, F = int(rng.integers(20, 120)), int(rng.integers(3, 10))
    X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
    y = rng.integers(0, 2, size=n)
    costs = rng.integers(1, 11, size=F)
    d = int(rng.integers(1, 5))
    kw = dict(max_depth=d, alpha=0.5, beta=0.05, min_leaf=int(rng.integers(1, 4)))
    a = OptimalTree(**kw).fit(X, y, costs)
    b = OptimalTree(**kw).fit(X, y, costs, attributes=np.arange(F)[::-1])
    assert a.objective_int_ == b.objective_int_
    assert shape(a.tree_) == shape(b.tree_)
    ga = GreedyTree(lam=1.0).fit(X, y, costs)
    gb = GreedyTree(lam=1.0).fit(X, y, costs, attributes=np.arange(F))
    assert shape(ga.tree_) == shape(gb.tree_)


@pytest.mark.parametrize("seed", range(30))
def test_larger_instances_all_variants_agree(seed):
    """No brute force at this size: every solver variant and backend must
    report the same J, the J must be the tree's evaluated J, and it can only
    be below the per-test optimum."""
    rng = np.random.default_rng(900 + seed)
    n = int(rng.integers(60, 300))
    X, attributes = one_hot_instance(rng, n, list(rng.integers(2, 6, size=int(rng.integers(3, 6)))))
    y = (X[:, 0] ^ (rng.random(n) < 0.3)).astype(int)
    costs = rng.integers(1, 11, size=attributes.max() + 1)[attributes]
    d = int(rng.integers(2, 5))
    kw = dict(max_depth=d, alpha=float(rng.choice(ALPHAS)), beta=0.02,
              min_leaf=int(rng.choice(MIN_LEAFS)))
    obj = Objective(kw["alpha"], kw["beta"], kw["min_leaf"], costs, attributes)
    values = set()
    for variant, nb in itertools.product(VARIANTS[1:], BACKENDS):
        m = OptimalTree(use_numba=nb, **kw, **variant).fit(X, y, costs, attributes=attributes)
        assert obj.evaluate(m.tree_, X, y) == m.objective_int_
        values.add(m.objective_int_)
    assert len(values) == 1
    per_test = OptimalTree(**kw).fit(X, y, costs)
    assert values.pop() <= per_test.objective_int_


# ----------------------------------------------------------------------
# Evaluator, pruning, expected cost
# ----------------------------------------------------------------------
def test_evaluate_pays_each_attribute_once():
    # root: test 0 (attr 0); left child: test 1 (attr 0, free); right child: test 2 (attr 1)
    X = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 1]], dtype=np.uint8)
    y = np.array([0, 1, 0, 1])
    costs = np.array([3, 3, 7])
    attributes = np.array([0, 0, 1])
    L = lambda c: Node(counts=np.array(c))
    tree = Node(counts=np.array([2, 2]), feature=0,
                left=Node(counts=np.array([1, 1]), feature=1, left=L([1, 0]), right=L([0, 1])),
                right=Node(counts=np.array([1, 1]), feature=2, left=L([1, 0]), right=L([0, 1])))
    # per path: left rows pay 3 (attr 0 once), right rows pay 3 + 7
    np.testing.assert_array_equal(path_costs(tree, X, costs, attributes), [3, 3, 10, 10])
    np.testing.assert_array_equal(path_costs(tree, X, costs), [6, 6, 10, 10])
    obj = Objective(0.0, 1.0, 1, costs, attributes)
    assert obj.to_float(obj.evaluate(tree, X, y)) == 3 + 3 + 10 + 10
    assert obj.path_cost((0, 1)) == 3 and obj.path_cost((0, 2)) == 10
    assert obj.split_overhead(1, 2, obj.pay(0, 0)) == 0          # free below a split on 0


@pytest.mark.parametrize("seed", range(20))
def test_prune_matches_evaluate(seed):
    rng = np.random.default_rng(1300 + seed)
    n = 150
    X, attributes = one_hot_instance(rng, n, [4, 3, 5, 2])
    y = rng.integers(0, 2, size=n)
    costs = make_attribute_costs(attributes, "random", seed)
    g = GreedyTree(lam=1.0, theta=0.0, max_depth=4).fit(X, y, costs, attributes=attributes)
    obj = Objective(0.3, 0.02, 1, costs, attributes)
    value, pruned = obj.prune(g.tree_)
    assert obj.evaluate(pruned, X, y) == value
    assert value <= obj.evaluate(g.tree_, X, y)


def test_expected_cost_uses_attributes():
    rng = np.random.default_rng(7)
    X, attributes = one_hot_instance(rng, 400, [5, 5, 4])
    y = (X[:, 1] | X[:, 7]).astype(int)
    costs = make_attribute_costs(attributes, "random", 3)
    g = GreedyTree(lam=1.0).fit(X, y, costs, attributes=attributes)
    pt = path_costs(g.tree_, X, costs, attributes)
    assert g.expected_cost(X) == pytest.approx(pt.mean())
    assert g.expected_cost(X) <= path_costs(g.tree_, X, costs).mean()


# ----------------------------------------------------------------------
# Greedy cost term
# ----------------------------------------------------------------------
def test_greedy_prefers_free_tests():
    """After a split on attribute 0, its other bins cost nothing; the greedy
    takes a useful free test before an expensive one."""
    rng = np.random.default_rng(3)
    n = 600
    X, attributes = one_hot_instance(rng, n, [4, 2])        # tests 0..3 (attr 0), 4 (attr 1)
    lvl = X[:, :4].argmax(axis=1)
    y = np.isin(lvl, [1, 3]).astype(int)                     # needs two bins of attr 0
    costs = np.array([10, 10, 10, 10, 1])
    g = GreedyTree(lam=1.0, max_depth=2).fit(X, y, costs, attributes=attributes)
    assert attributes[g.tree_.feature] in (0, 1)
    if attributes[g.tree_.feature] == 0:
        for child in (g.tree_.left, g.tree_.right):
            assert child.is_leaf or attributes[child.feature] == 0
    # every path pays attribute 0 at most once
    assert path_costs(g.tree_, X, costs, attributes).max() <= 11


def test_warm_start_with_attributes():
    rng = np.random.default_rng(11)
    X, attributes = one_hot_instance(rng, 200, [3, 4, 2, 3])
    y = (X[:, 0] | X[:, 4]).astype(int)
    costs = make_attribute_costs(attributes, "random", 1)
    a = OptimalTree(max_depth=3, beta=0.01).fit(X, y, costs, attributes=attributes)
    b = OptimalTree(max_depth=3, beta=0.01, warm_start=True).fit(X, y, costs, attributes=attributes)
    assert a.objective_int_ == b.objective_int_
    assert b.warm_start_value_ >= b.objective_int_


# ----------------------------------------------------------------------
# Helpers and guards
# ----------------------------------------------------------------------
def test_attribute_index_from_feature_names():
    names = ["sex=male", "job=admin", "job=blue-collar", "job=x=y",
             "age in [17,30)", "age in [30,45)", "balance in [-8.02e+03,1e+03)"]
    np.testing.assert_array_equal(attribute_index(names), [0, 1, 1, 1, 2, 2, 3])


def test_make_attribute_costs():
    attributes = np.array([0, 0, 1, 2, 2, 2])
    np.testing.assert_array_equal(make_attribute_costs(attributes, "unit"), np.ones(6))
    c = make_attribute_costs(attributes, "random", 5)
    assert c[0] == c[1] and c[3] == c[4] == c[5]
    assert c.min() >= 1 and c.max() <= 10


def test_inconsistent_attribute_costs_rejected():
    X = np.zeros((4, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        OptimalTree().fit(X, [0, 1, 0, 1], costs=[1, 2, 3], attributes=[0, 0, 1])
    with pytest.raises(ValueError):
        OptimalTree().fit(X, [0, 1, 0, 1], costs=[1, 1, 3], attributes=[0, 0])


def test_hybrid_rejects_attribute_costs():
    rng = np.random.default_rng(0)
    X, attributes = one_hot_instance(rng, 50, [3, 2])
    y = rng.integers(0, 2, size=50)
    g = GreedyTree().fit(X, y, attributes=attributes)
    with pytest.raises(NotImplementedError):
        HybridTree().fit(X, y, greedy=g)


# ----------------------------------------------------------------------
# Experiment script (synthetic stand-in, no download)
# ----------------------------------------------------------------------
def test_attr_costs_experiment_runs(tmp_path):
    from experiments import attr_costs
    df = attr_costs.main(["--synthetic", "--datasets", "breast-cancer-wisconsin",
                          "--seeds", "0", "--results", str(tmp_path)])
    assert set(df.method) == {"optimal_per_test", "optimal_per_attr", "ec45_per_test", "ec45_per_attr"}
    # attribute accounting never exceeds per-test accounting of the same tree
    assert (df.train_cost_attr <= df.train_cost_test + 1e-9).all()
    # under the attribute objective the attribute optimum is never worse
    p = pd.read_csv(tmp_path / "attr_costs_synthetic_paired.csv")
    assert (p.J_attr_of_attr_tree <= p.J_attr_of_test_tree + 1e-9).all()
    for name in ("attr_costs_synthetic.csv", "attr_costs_synthetic_summary.csv"):
        assert (tmp_path / name).exists()
