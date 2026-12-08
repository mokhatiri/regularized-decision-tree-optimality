"""The numba depth-2 backend gives the same J and the same tree as the numpy one."""
import itertools

import numpy as np
import pytest

pytest.importorskip("numba")

from bruteforce import brute_force_optimum
from costtree import Objective, OptimalTree
from costtree.data import merge_rows
from costtree.depth2 import SparseRows, pair_counts, resolve_use_numba, solve_depth2
from test_optimal import VARIANTS, check_solution, random_instance


def tree_key(node):
    """Everything that defines a fitted tree: structure, features, counts."""
    if node.feature is None:
        return ("leaf", tuple(int(c) for c in node.counts))
    return (int(node.feature), tuple(int(c) for c in node.counts),
            tree_key(node.left), tree_key(node.right))


def fit_both(X, y, costs, **params):
    a = OptimalTree(use_numba=True, **params).fit(X, y, costs)
    b = OptimalTree(use_numba=False, **params).fit(X, y, costs)
    assert a.use_numba_ and not b.use_numba_
    return a, b


@pytest.mark.parametrize("seed", range(150))
def test_numba_matches_brute_force_and_numpy(seed):
    """The brute-force oracle instances of test_optimal, for every solver variant."""
    X, y, costs, depth, params = random_instance(seed)
    obj = Objective(params["alpha"], params["beta"], params["min_leaf"], costs)
    expected = brute_force_optimum(X, np.unique(y, return_inverse=True)[1], depth, obj)
    for variant in VARIANTS:
        nb, py = fit_both(X, y, costs, max_depth=depth, **params, **variant)
        check_solution(nb, X, y, costs, depth, params)
        assert nb.objective_int_ == expected == py.objective_int_, (variant, params, depth)
        assert tree_key(nb.tree_) == tree_key(py.tree_), (variant, params, depth)


@pytest.mark.parametrize("seed", range(40))
def test_numba_matches_numpy_on_random_datasets(seed):
    """Larger random data (up to 300 rows, 14 features, depth 4, 2-3 classes)."""
    rng = np.random.default_rng(10_000 + seed)
    n, F = int(rng.integers(30, 300)), int(rng.integers(3, 15))
    k = 3 if seed % 4 == 0 else 2
    X = (rng.random((n, F)) < rng.uniform(0.1, 0.6)).astype(np.uint8)
    y = rng.integers(0, k, size=n)
    costs = rng.integers(1, 11, size=F) if seed % 2 else np.ones(F, dtype=np.int64)
    params = dict(max_depth=int(rng.integers(2, 5)), alpha=float(rng.choice([0.0, 0.5, 2.0])),
                  beta=float(rng.choice([0.0, 0.003, 0.05, 0.3])),
                  min_leaf=int(rng.choice([1, 2, 5])))
    nb, py = fit_both(X, y, costs, **params)
    assert nb.objective_int_ == py.objective_int_
    assert tree_key(nb.tree_) == tree_key(py.tree_)
    assert nb.stats_ == py.stats_          # same search, not just the same answer


def test_kernels_match_numpy_directly():
    """Pair counts and the depth-2 minimisation, including tie-heavy inputs."""
    rng = np.random.default_rng(7)
    for trial in range(200):
        n, F, k = int(rng.integers(1, 60)), int(rng.integers(1, 9)), int(rng.integers(2, 4))
        X = (rng.random((n, F)) < 0.4).astype(np.uint8)
        y = rng.integers(0, k, size=n)
        Xu, Cu = merge_rows(X, y, k)
        rows = np.sort(rng.choice(len(Xu), size=int(rng.integers(1, len(Xu) + 1)),
                                  replace=False)).astype(np.int32)
        a = pair_counts(Xu.astype(np.float64), Cu, rows)
        b = SparseRows(Xu, Cu).pair_counts(rows)
        for u, v in ((a.tot, b.tot), (a.fq1, b.fq1), (a.fq2, b.fq2)):
            assert u.dtype == v.dtype and np.array_equal(u, v)
        costs = np.ones(F, dtype=np.int64) if trial % 2 else rng.integers(1, 11, size=F)
        for alpha, beta, m, d in itertools.product([0.0, 1.0], [0.0, 0.1], [1, 3], [1, 2]):
            obj = Objective(alpha, beta, m, costs)
            v1, t1 = solve_depth2(a, d, obj, use_numba=False)
            v2, t2 = solve_depth2(a, d, obj, use_numba=True)
            assert v1 == v2 and tree_key(t1) == tree_key(t2)


def test_fallback_flag(monkeypatch):
    X = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=np.uint8)
    y = np.array([0, 1, 1, 0])
    monkeypatch.setenv("COSTTREE_NUMBA", "0")
    assert resolve_use_numba(None) is False
    assert OptimalTree(max_depth=2).fit(X, y).use_numba_ is False
    monkeypatch.setenv("COSTTREE_NUMBA", "1")
    assert resolve_use_numba(None) is True
    assert OptimalTree(max_depth=2).fit(X, y).use_numba_ is True
    assert OptimalTree(max_depth=2, use_numba=False).fit(X, y).use_numba_ is False


def test_speedup_script(tmp_path, monkeypatch):
    """experiments/speedup.py: synthetic shapes, equal backends, CSV merge keeps other rows."""
    import os
    import sys
    import pandas as pd
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "experiments"))
    import speedup
    for name, (n, groups, _) in speedup.SYNTHETIC.items():
        X, y, costs = speedup.synthetic(name)
        assert X.shape == (n, sum(groups)) and len(costs) == X.shape[1]
        assert (X.sum(axis=1) == len(groups)).all()          # one bin per group
    out = tmp_path / "speedup.csv"
    monkeypatch.setattr(speedup, "OUT", str(out))
    pd.DataFrame([dict(data="real", dataset="breast-cancer-wisconsin", depth=3, speedup=9.9)]).to_csv(out, index=False)
    speedup.main(["--synthetic", "--repeats", "1", "--datasets", "breast-cancer-wisconsin", "--depths", "3"])
    df = pd.read_csv(out)
    assert set(df["data"]) == {"real", "synthetic"} and len(df) == 2
    syn = df[df["data"] == "synthetic"].iloc[0]
    assert syn["J_equal"] and syn["tree_equal"] and syn["n_features"] == 45
