"""Exactness of the DP (Part 1) against brute force, plus sanity limits."""
import itertools
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from bruteforce import brute_force_optimum
from costtree import Objective, OptimalTree
from costtree.tree import count_splits, tree_depth

ALPHAS = [0.0, 0.5, 2.0]
BETAS = [0.0, 0.05, 0.3]
MIN_LEAFS = [1, 2, 3]

# every combination of the solver's optional components must be exact
VARIANTS = [
    dict(use_depth2=False, use_bounds=False, use_similarity_lb=False),   # plain DP
    dict(use_depth2=True, use_bounds=False, use_similarity_lb=False),
    dict(use_depth2=False, use_bounds=True, use_similarity_lb=False),
    dict(use_depth2=False, use_bounds=True, use_similarity_lb=True),
    dict(use_depth2=True, use_bounds=True, use_similarity_lb=True),      # default
    dict(warm_start=True),
]


def random_instance(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 13))
    F = int(rng.integers(2, 6))
    k = 3 if seed % 7 == 0 else 2                      # some multi-class instances
    X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
    y = rng.integers(0, k, size=n)
    costs = rng.integers(1, 11, size=F) if seed % 2 else np.ones(F, dtype=np.int64)
    depth = int(rng.integers(1, 4))
    params = dict(alpha=float(rng.choice(ALPHAS)), beta=float(rng.choice(BETAS)),
                  min_leaf=int(rng.choice(MIN_LEAFS)))
    return X, y, costs, depth, params


def check_solution(model, X, y, costs, depth, params):
    y_enc = np.searchsorted(model.classes_, y)
    obj = Objective(params["alpha"], params["beta"], params["min_leaf"], costs)
    # the tree really has the reported value, is within depth, and is feasible
    assert obj.evaluate(model.tree_, X, y_enc) == model.objective_int_
    assert tree_depth(model.tree_) <= depth
    return obj, y_enc


@pytest.mark.parametrize("seed", range(150))
def test_dp_matches_brute_force(seed):
    X, y, costs, depth, params = random_instance(seed)
    obj_ref = Objective(params["alpha"], params["beta"], params["min_leaf"], costs)
    y_enc = np.unique(y, return_inverse=True)[1]
    expected = brute_force_optimum(X, y_enc, depth, obj_ref)
    for variant in VARIANTS:
        m = OptimalTree(max_depth=depth, **params, **variant).fit(X, y, costs)
        check_solution(m, X, y, costs, depth, params)
        assert m.objective_int_ == expected, (variant, params, depth)


def test_full_grid_on_fixed_instances():
    """Every (alpha, beta, m) combination, unit and random costs, depth 1..3."""
    rng = np.random.default_rng(12345)
    for trial in range(4):
        X = rng.integers(0, 2, size=(12, 5)).astype(np.uint8)
        y = rng.integers(0, 2, size=12)
        for costs in (np.ones(5, dtype=np.int64), rng.integers(1, 11, size=5)):
            for a, b, m, d in itertools.product(ALPHAS, BETAS, MIN_LEAFS, [1, 2, 3]):
                params = dict(alpha=a, beta=b, min_leaf=m)
                expected = brute_force_optimum(X, y, d, Objective(a, b, m, costs))
                got = OptimalTree(max_depth=d, **params).fit(X, y, costs)
                check_solution(got, X, y, costs, d, params)
                assert got.objective_int_ == expected


def test_warm_start_does_not_change_the_optimum():
    rng = np.random.default_rng(7)
    X = rng.integers(0, 2, size=(400, 10)).astype(np.uint8)
    y = (X[:, 0] ^ X[:, 3] | (rng.random(400) < 0.15)).astype(int)
    costs = rng.integers(1, 11, size=10)
    for d, b, m in itertools.product([2, 3, 4], [0.0, 0.02], [1, 10]):
        cold = OptimalTree(max_depth=d, alpha=1.0, beta=b, min_leaf=m).fit(X, y, costs)
        warm = OptimalTree(max_depth=d, alpha=1.0, beta=b, min_leaf=m, warm_start=True).fit(X, y, costs)
        assert warm.objective_int_ == cold.objective_int_
        assert warm.warm_start_value_ >= warm.objective_int_


def test_objective_pruning_of_greedy_trees():
    """Objective.prune (used for the warm start) returns a feasible tree whose
    directly evaluated J equals the returned value and bounds the optimum."""
    from costtree import GreedyTree
    rng = np.random.default_rng(8)
    for trial in range(30):
        X = rng.integers(0, 2, size=(150, 8)).astype(np.uint8)
        y = (X[:, 0] & X[:, 1] | (rng.random(150) < 0.2)).astype(int)
        costs = rng.integers(1, 11, size=8)
        a, b, m, d = rng.choice([0, 1, 5]), rng.choice([0, 0.01, 0.05]), int(rng.choice([1, 5])), 3
        obj = Objective(float(a), float(b), m, costs)
        g = GreedyTree(lam=float(rng.choice([0, 10])), max_depth=d, min_leaf=m, theta=0).fit(X, y, costs)
        value, pruned = obj.prune(g.tree_)
        assert obj.evaluate(pruned, X, y) == value <= obj.evaluate(g.tree_, X, y)
        opt = OptimalTree(max_depth=d, alpha=float(a), beta=float(b), min_leaf=m).fit(X, y, costs)
        assert opt.objective_int_ <= value


# --------------------------------------------------------------------------
# Sanity limits
# --------------------------------------------------------------------------
def min_errors_brute(X, y, depth):
    return brute_force_optimum(X, y, depth, Objective(0.0, 0.0, 1, np.ones(X.shape[1]))) // 10**6


def test_beta0_alpha0_m1_is_plain_error_minimisation():
    rng = np.random.default_rng(3)
    for _ in range(40):
        X = rng.integers(0, 2, size=(12, 5)).astype(np.uint8)
        y = rng.integers(0, 2, size=12)
        for d in (1, 2, 3):
            m = OptimalTree(max_depth=d).fit(X, y)
            errors = int(np.sum(m.predict(X) != y))
            assert errors == min_errors_brute(X, y, d)
            assert m.objective_int_ == errors * 10**6


def test_huge_beta_returns_a_single_leaf():
    rng = np.random.default_rng(4)
    X = rng.integers(0, 2, size=(200, 8)).astype(np.uint8)
    y = (X[:, 0] | X[:, 1]).astype(int)
    m = OptimalTree(max_depth=3, beta=1e3).fit(X, y, rng.integers(1, 11, 8))
    assert count_splits(m.tree_) == 0
    m = OptimalTree(max_depth=3, alpha=1e6).fit(X, y)
    assert count_splits(m.tree_) == 0
    # sanity: with beta = 0 the same data gives a perfect tree
    assert OptimalTree(max_depth=3).fit(X, y).objective_int_ == 0


def test_unit_cost_beta_term_is_average_depth():
    """With unit costs, (beta term)/(beta N) = average depth of the examples."""
    rng = np.random.default_rng(5)
    X = rng.integers(0, 2, size=(300, 6)).astype(np.uint8)
    y = (X[:, 0] ^ X[:, 1]).astype(int)
    m = OptimalTree(max_depth=3, beta=0.01).fit(X, y)
    errors = int(np.sum(m.predict(X) != y))
    beta_term = m.objective_int_ - errors * 10**6     # alpha = 0
    assert beta_term == pytest.approx(0.01 * 10**6 * len(y) * m.expected_cost(X))


# --------------------------------------------------------------------------
# Comparison with the original MurTree binary (beta = alpha = 0, m = 1)
# --------------------------------------------------------------------------
MURTREE = os.environ.get("MURTREE_EXE")


@pytest.mark.skipif(not MURTREE or not os.path.exists(MURTREE),
                    reason="set MURTREE_EXE to a compiled MurTree binary")
def test_matches_original_murtree():
    rng = np.random.default_rng(11)
    tmp = tempfile.mkdtemp()
    try:
        for trial in range(12):
            n, F = int(rng.integers(50, 400)), int(rng.integers(5, 14))
            X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
            y = ((X[:, 0] & X[:, 1]) | X[:, 2] ^ (rng.random(n) < 0.2)).astype(int)
            path = os.path.join(tmp, f"d{trial}.txt")
            np.savetxt(path, np.column_stack([y, X]), fmt="%d")
            for d in (2, 3, 4):
                out = subprocess.run([MURTREE, "-file", path, "-max-depth", str(d),
                                      "-max-num-nodes", str(2**d - 1), "-time", "600"],
                                     capture_output=True, text=True, check=True).stdout
                murtree_err = int(out.split("MISCLASSIFICATION SCORE:")[1].split()[0])
                ours = OptimalTree(max_depth=d).fit(X, y)
                assert ours.objective_int_ == murtree_err * 10**6, (trial, d)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
