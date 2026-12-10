"""MurTree's specialised depth-2 solver (Sec. 4.3), extended to the objective J.

Phase 1 (frequency counting).  For the examples D at a node and each class y:

    tot[y]        = |D^y|
    fq1[f, y]     = |D^y(f)|               (feature f present)
    fq2[y, f, g]  = |D^y(f, g)|            (both present)

computed as matrix products (X^T C and X^T diag(C_y) X), weighted by the
multiplicities of merged rows.

Phase 2 (tree from counts).  MurTree's Eqs. 2-5 give every polarity combination
(e.g. |D^y(f, not g)| = fq1[f,y] - fq2[y,f,g]).  For a root f and a child g, J of
the subtree needs only these counts plus constants:

    split overhead    alpha + beta * c(f) * |D|
    child split       alpha + beta * c(g) * |D(+-f)|
    leaf errors       |D(...)| - max_y |D^y(...)|
    feasibility       |D(+-f, +-g)| >= m

so the best left/right child of every root f is found independently, in
O(|F|^2) vectorised work (notes/derivation.md, Claim 2).

Two backends compute the same integers and pick the same tree:
  * "python": numpy (BLAS matrix products + vectorised minimisation);
  * "numba":  costtree._numba_kernels (sparse pair counting + one fused loop),
    used when numba is installed, unless disabled with the environment variable
    COSTTREE_NUMBA=0 or OptimalTree(use_numba=False).
"""
from __future__ import annotations

from dataclasses import dataclass

import os

import numpy as np

from .objective import SCALE, Objective
from .tree import Node

INF = np.int64(2**61)

try:
    from . import _numba_kernels as _nb
    NUMBA_AVAILABLE = True
except ImportError:          # numba not installed: pure numpy path only
    _nb = None
    NUMBA_AVAILABLE = False


def resolve_use_numba(use_numba=None) -> bool:
    """None = use numba if it is installed and COSTTREE_NUMBA is not "0"."""
    if use_numba is None:
        return NUMBA_AVAILABLE and os.environ.get("COSTTREE_NUMBA", "1") != "0"
    if use_numba and not NUMBA_AVAILABLE:
        raise ImportError("use_numba=True but numba is not installed")
    return bool(use_numba)


@dataclass
class PairCounts:
    tot: np.ndarray   # (k,)
    fq1: np.ndarray   # (F, k)
    fq2: np.ndarray   # (k, F, F)

    def __sub__(self, other: "PairCounts") -> "PairCounts":
        return PairCounts(self.tot - other.tot, self.fq1 - other.fq1, self.fq2 - other.fq2)


def pair_counts(Xf: np.ndarray, C: np.ndarray, rows: np.ndarray) -> PairCounts:
    """Frequency counts for the merged rows `rows`.

    Xf: float64 copy of the binary matrix (BLAS matrix products are exact for
    integer counts below 2**53).  C: (U, k) class counts of the merged rows.
    """
    Xs = Xf[rows]
    Cs = C[rows].astype(np.float64)
    tot = Cs.sum(axis=0)
    fq1 = Xs.T @ Cs
    fq2 = np.stack([(Xs * Cs[:, [y]]).T @ Xs for y in range(C.shape[1])])
    as_int = lambda a: np.rint(a).astype(np.int64)
    return PairCounts(as_int(tot), as_int(fq1), as_int(fq2))


class SparseRows:
    """CSR form of the merged binary matrix, for the numba pair counter."""

    def __init__(self, X: np.ndarray, C: np.ndarray):
        self.indptr, self.indices = _nb.to_csr(X)
        self.C = np.ascontiguousarray(C, dtype=np.int64)
        self.n_features = X.shape[1]

    def pair_counts(self, rows: np.ndarray) -> PairCounts:
        return PairCounts(*_nb.pair_counts_kernel(self.indptr, self.indices, self.C,
                                                  np.ascontiguousarray(rows), self.n_features))

    def feature_class_counts(self, rows: np.ndarray) -> np.ndarray:
        """(F, k) class counts of D(f) for every feature f."""
        return _nb.feature_class_counts_kernel(self.indptr, self.indices, self.C,
                                               np.ascontiguousarray(rows), self.n_features)


def _errors(a: np.ndarray) -> np.ndarray:
    """Leaf misclassifications for class-count arrays with classes on axis 0."""
    return a.sum(axis=0) - a.max(axis=0)


def _best_child(child_counts, child_weight, leaf_counts, obj: Objective, child_costs=None):
    """For every root f, the best subtree (leaf, or a split on some g) on one side.

    child_counts: (A, B) = per-class counts (k, F, F) of the two grandchildren
                  [g = 0, g = 1] on this side of root f, indexed [y, f, g].
    child_weight: (F,) weight of this side for each root f.
    leaf_counts:  (k, F) class counts of this side for each root f.
    child_costs:  optional (F, F) cost of g below root f (attribute-level
                  costs); default obj.costs for every f.
    Returns (value (F,), best g (F,) or -1 for a leaf).
    """
    g0, g1 = child_counts
    leaf_val = SCALE * _errors(leaf_counts)                         # (F,)
    w0, w1 = g0.sum(axis=0), g1.sum(axis=0)                         # (F, F)
    cost_term = (np.outer(child_weight, obj.costs) if child_costs is None
                 else child_weight[:, None] * child_costs)
    split_val = (obj.a
                 + obj.b * cost_term                                # beta*c(g)*|D(+-f)|
                 + SCALE * (_errors(g0) + _errors(g1)))
    feasible = (w0 >= obj.min_leaf) & (w1 >= obj.min_leaf)
    split_val = np.where(feasible, split_val, INF)
    g_best = split_val.argmin(axis=1)
    v_split = split_val[np.arange(len(g_best)), g_best]
    use_split = v_split < leaf_val                                  # ties -> leaf
    return np.where(use_split, v_split, leaf_val), np.where(use_split, g_best, -1)


def solve_depth2(counts: PairCounts, depth: int, obj: Objective, use_numba: bool = False,
                 paid: int = 0):
    """Exact optimum of J over trees of depth <= `depth` (1 or 2).

    `paid`: attributes already paid on the path above (attribute-level costs,
    see Objective); then a root f costs 0 if attr(f) is paid, and a child g
    costs 0 if attr(g) is paid or equals attr(f).  That case always uses the
    numpy path (the numba kernel takes one cost per test).

    Returns (J_int, Node).  No upper bound is needed: this is cheap and exact.
    """
    assert depth in (1, 2)
    attr_costs = obj.attr_mode
    if use_numba and not attr_costs:
        return _solve_depth2_numba(counts, depth, obj)
    tot, fq1, fq2 = counts.tot, counts.fq1, counts.fq2
    W = int(tot.sum())
    F1 = fq1.T                                   # (k, F): class counts of D(f)
    F0 = tot[:, None] - F1                       # (k, F): class counts of D(not f)
    W1, W0 = F1.sum(axis=0), F0.sum(axis=0)

    leaf_value = obj.leaf_value(tot)
    best_value, best_tree = leaf_value, Node(counts=tot.copy())

    if depth == 1:
        right_val, right_g = SCALE * _errors(F1), np.full(len(W1), -1)
        left_val, left_g = SCALE * _errors(F0), np.full(len(W0), -1)
    else:
        A11 = fq2                                          # f=1, g=1
        A10 = F1[:, :, None] - fq2                         # f=1, g=0
        A01 = F1[:, None, :] - fq2                         # f=0, g=1
        A00 = tot[:, None, None] - F1[:, :, None] - F1[:, None, :] + fq2
        child_costs = obj.child_costs(paid) if attr_costs else None
        right_val, right_g = _best_child((A10, A11), W1, F1, obj, child_costs)
        left_val, left_g = _best_child((A00, A01), W0, F0, obj, child_costs)

    root_costs = obj.effective_costs(paid) if attr_costs else obj.costs
    root_val = obj.a + obj.b * root_costs * W + left_val + right_val
    feasible = (W1 >= obj.min_leaf) & (W0 >= obj.min_leaf)
    root_val = np.where(feasible, root_val, INF)
    f = int(root_val.argmin())
    if root_val[f] < best_value:
        best_value = int(root_val[f])

        def side(g, cnt_side, A_g0, A_g1):
            """Leaf (g < 0) or a split on g whose children have counts A[:, f, g]."""
            if g < 0:
                return Node(counts=cnt_side.copy())
            return Node(counts=cnt_side.copy(), feature=g,
                        left=Node(counts=A_g0[:, f, g].copy()),
                        right=Node(counts=A_g1[:, f, g].copy()))

        if depth == 2:
            left = side(int(left_g[f]), F0[:, f], A00, A01)
            right = side(int(right_g[f]), F1[:, f], A10, A11)
        else:
            left, right = Node(counts=F0[:, f].copy()), Node(counts=F1[:, f].copy())
        best_tree = Node(counts=tot.copy(), feature=f, left=left, right=right)
    return int(best_value), best_tree


def _solve_depth2_numba(counts: PairCounts, depth: int, obj: Objective):
    """Same result as the numpy path of solve_depth2 (value and tree)."""
    tot, fq1, fq2 = counts.tot, counts.fq1, counts.fq2
    leaf_value = obj.leaf_value(tot)
    value, f, lg, rg = _nb.solve_depth2_kernel(
        tot, np.ascontiguousarray(fq1), np.ascontiguousarray(fq2), obj.costs,
        obj.a, obj.b, SCALE, obj.min_leaf, depth, int(INF), leaf_value)
    if f < 0:
        return int(leaf_value), Node(counts=tot.copy())
    F1 = fq1[f].copy()                     # class counts of D(f)
    F0 = tot - F1                          # class counts of D(not f)

    def side(g, cnt_side, present):
        if g < 0:
            return Node(counts=cnt_side.copy())
        if present:                        # f = 1: g = 1 / g = 0
            c1 = fq2[:, f, g].copy()
            c0 = F1 - c1
        else:                              # f = 0: g = 1 / g = 0
            c1 = fq1[g] - fq2[:, f, g]
            c0 = tot - F1 - fq1[g] + fq2[:, f, g]
        return Node(counts=cnt_side.copy(), feature=g, left=Node(counts=c0), right=Node(counts=c1))

    left, right = side(int(lg), F0, False), side(int(rg), F1, True)
    return int(value), Node(counts=tot.copy(), feature=int(f), left=left, right=right)
