"""Empirical checks of every lower bound used by the solver (derivation Sec. 3).

A lower bound is only safe if it never exceeds the true optimum J(D, d).
True optima come from the plain DP (no bounds), itself verified against brute
force in test_optimal.py.
"""
import numpy as np
import pytest

from costtree.data import merge_rows
from costtree.objective import SCALE, Objective
from costtree.optimal import _Solver

BIG = 2**62


def true_value(Xu, Cu, obj, rows, d):
    plain = _Solver(Xu, Cu, obj, use_depth2=False, use_bounds=False, use_similarity_lb=False)
    return plain.solve(np.asarray(rows, dtype=np.int64), d, BIG)[0]


def random_data(rng, n, F, k=2):
    X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
    y = rng.integers(0, k, size=n)
    return merge_rows(X, y, k)


# --------------------------------------------------------------------------
# The brief's similarity bound is wrong for m >= 2
# --------------------------------------------------------------------------
def test_counterexample_from_derivation():
    """Rows a,b: (f=0, y=0); c, e: (f=1, y=1); m = 2, d = 1, alpha = beta = 0."""
    X = np.array([[0], [0], [1], [1]], dtype=np.uint8)
    y = np.array([0, 0, 1, 1])
    obj = Objective(0.0, 0.0, 2, np.ones(1))
    same = np.array([0, 1, 2])          # {a, b, c}
    new = np.array([0, 1, 2, 3])        # {a, b, c, e}
    # rows are not merged here on purpose (a, b and c, e are identical rows)
    Xu, Cu = X, np.eye(2, dtype=np.int64)[y]
    J_same = true_value(Xu, Cu, obj, same, 1)
    J_new = true_value(Xu, Cu, obj, new, 1)
    assert J_same == 1 * SCALE and J_new == 0
    # brief's bound with D_old = D_same (D_out empty): LB = J(D_old) = 1 > J(D_new) = 0
    assert J_same - 0 > J_new
    # the corrected bound is switched off here (m >= 2 and D_in non-empty)
    s = _Solver(Xu, Cu, obj)
    s.similar[1] = [(same, J_same)]
    assert s._similarity_lb(new, 1) <= J_new


def test_uncorrected_bound_fails_on_random_data_for_m_at_least_2():
    rng = np.random.default_rng(0)
    violations = 0
    for _ in range(400):
        Xu, Cu = random_data(rng, 14, 3)
        obj = Objective(0.0, 0.0, 3, np.ones(3))
        old = np.sort(rng.choice(len(Xu), size=rng.integers(2, len(Xu) + 1), replace=False))
        new = np.sort(rng.choice(len(Xu), size=rng.integers(2, len(Xu) + 1), replace=False))
        d = 2
        out = np.setdiff1d(old, new)
        brief_lb = (true_value(Xu, Cu, obj, old, d)
                    - Cu[out].sum() * (SCALE + obj.b * obj.max_path_cost(d)))
        violations += brief_lb > true_value(Xu, Cu, obj, new, d)
    assert violations > 0   # the claim in the brief is indeed false


# --------------------------------------------------------------------------
# The corrected similarity bound (as implemented) is valid
# --------------------------------------------------------------------------
@pytest.mark.parametrize("m", [1, 2, 3])
def test_corrected_similarity_bound_never_exceeds_optimum(m):
    rng = np.random.default_rng(100 + m)
    checked = 0
    for trial in range(1500):
        Xu, Cu = random_data(rng, int(rng.integers(6, 16)), int(rng.integers(2, 5)))
        obj = Objective(float(rng.choice([0, 0.5, 2])), float(rng.choice([0, 0.05, 0.3])), m,
                        rng.integers(1, 11, size=Xu.shape[1]))
        d = int(rng.integers(1, 4))
        U = len(Xu)
        old = np.sort(rng.choice(U, size=rng.integers(1, U + 1), replace=False))
        if m > 1 and trial % 2:   # make the subset case (where it is valid) frequent
            new = np.sort(rng.choice(old, size=rng.integers(1, len(old) + 1), replace=False))
        else:
            new = np.sort(rng.choice(U, size=rng.integers(1, U + 1), replace=False))
        s = _Solver(Xu, Cu, obj)
        # store the *true* optimum of D_old, or a weaker lower bound of it
        J_old = true_value(Xu, Cu, obj, old, d)
        s.similar[d] = [(old, J_old if trial % 3 else J_old // 2)]
        assert s._similarity_lb(new, d) <= true_value(Xu, Cu, obj, new, d)
        checked += 1
    assert checked == 1500


# --------------------------------------------------------------------------
# Cheap bound and all bounds stored in the cache during real searches
# --------------------------------------------------------------------------
def test_cheap_bound_never_exceeds_optimum():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        Xu, Cu = random_data(rng, int(rng.integers(3, 15)), int(rng.integers(1, 5)))
        obj = Objective(float(rng.choice([0, 0.5, 2])), float(rng.choice([0, 0.05, 0.3])),
                        int(rng.choice([1, 2, 3])), rng.integers(1, 11, size=Xu.shape[1]))
        rows = np.sort(rng.choice(len(Xu), size=rng.integers(1, len(Xu) + 1), replace=False))
        d = int(rng.integers(0, 4))
        s = _Solver(Xu, Cu, obj)
        leaf_val, split_lb = s._cheap_bound(rows, Cu[rows].sum(axis=0))
        assert min(leaf_val, split_lb) <= true_value(Xu, Cu, obj, rows, d)


def test_all_cached_lower_bounds_are_valid():
    """Run the full solver (all bounds on, with and without the depth-2 solver)
    and check every cache entry -- DL8.5's UB+1, MurTree's refined RLB and the
    similarity-improved bounds -- against the true optimum of that subproblem."""
    rng = np.random.default_rng(2)
    n_entries = n_lb_only = 0
    for trial in range(150):
        n, F = int(rng.integers(30, 120)), int(rng.integers(4, 8))
        X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
        y = ((X[:, 0] ^ X[:, 1]) | (rng.random(n) < 0.25)).astype(int)
        Xu, Cu = merge_rows(X, y, 2)
        obj = Objective(float(rng.choice([0, 0.5, 2])), float(rng.choice([0, 0.01, 0.1])),
                        int(rng.choice([1, 2, 4])), rng.integers(1, 11, size=F))
        d = int(rng.integers(2, 5))
        s = _Solver(Xu, Cu, obj, use_depth2=bool(trial % 2))
        s.hash_keys = False                   # keep the row sets readable in the cache keys
        rows = np.arange(len(Xu))
        s.solve(rows, d, obj.leaf_value(Cu.sum(axis=0)))
        for (key, dd), entry in s.cache.items():
            sub = np.frombuffer(key, dtype=rows.dtype)
            J = true_value(Xu, Cu, obj, sub, dd)
            assert entry.lb <= J
            if entry.value is not None:
                assert entry.value == J
            else:
                n_lb_only += 1
            n_entries += 1
    assert n_entries > 1000 and n_lb_only > 100
