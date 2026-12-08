"""Numba kernels for the depth-2 solver (REPORT section 6, item 1: speed).

Two hot spots, found by profiling bank-marketing-sized fits (see REPORT 4.5):
  * pair counting (`depth2.pair_counts`): ~60% of a depth-4 fit.  The numpy
    path does dense matrix products, O(n F^2 k) per call.  The binarised data
    is sparse (one-hot bins: ~20 ones in 76 columns), so here each merged row
    adds its class counts to the pairs of its *active* features only,
    O(n nnz^2) per call.
  * the minimisation over (f, g) in `depth2.solve_depth2`, which the numpy path
    does with several (k, F, F) temporaries; here it is one fused loop.

Both kernels compute exactly the same integers and make exactly the same choices
as the numpy path (same tie-breaking: first minimal index, ties go to the leaf);
tests/test_numba.py checks this.  Import this module only if numba is installed:
costtree.depth2 decides whether to use it.
"""
from __future__ import annotations

import numpy as np
from numba import njit


def to_csr(X: np.ndarray):
    """(indptr, indices) of the 1-entries of the binary matrix X, row by row."""
    X = np.asarray(X, dtype=bool)
    indptr = np.zeros(X.shape[0] + 1, dtype=np.int64)
    np.cumsum(X.sum(axis=1), out=indptr[1:])
    indices = np.nonzero(X)[1].astype(np.int32)      # row-major order
    return indptr, indices


@njit(cache=True, nogil=True)
def pair_counts_kernel(indptr, indices, C, rows, n_features):
    """tot (k,), fq1 (F, k), fq2 (k, F, F) for the merged rows `rows`.

    fq2[y, f, g] = sum over rows r with X[r, f] = X[r, g] = 1 of C[r, y];
    the diagonal is fq1[f, y], and the matrix is symmetric (both halves filled).
    """
    k = C.shape[1]
    F = n_features
    tot = np.zeros(k, dtype=np.int64)
    fq1 = np.zeros((F, k), dtype=np.int64)
    fq2 = np.zeros((k, F, F), dtype=np.int64)
    for t in range(rows.shape[0]):
        r = rows[t]
        s, e = indptr[r], indptr[r + 1]
        for y in range(k):
            c = C[r, y]
            if c == 0:
                continue
            tot[y] += c
            for a in range(s, e):
                f = indices[a]
                fq1[f, y] += c
                for b in range(a, e):          # upper triangle incl. diagonal
                    fq2[y, f, indices[b]] += c
    for y in range(k):                         # mirror (indices are sorted: f < g above)
        for f in range(F):
            for g in range(f + 1, F):
                fq2[y, g, f] = fq2[y, f, g]
    return tot, fq1, fq2


@njit(cache=True, nogil=True)
def feature_class_counts_kernel(indptr, indices, C, rows, n_features):
    """(F, k) class counts of D(f) for every feature f (= fq1 above)."""
    k = C.shape[1]
    out = np.zeros((n_features, k), dtype=np.int64)
    for t in range(rows.shape[0]):
        r = rows[t]
        for a in range(indptr[r], indptr[r + 1]):
            f = indices[a]
            for y in range(k):
                out[f, y] += C[r, y]
    return out


@njit(cache=True, nogil=True)
def _errors_of(cnt):
    s = 0
    mx = cnt[0]
    for y in range(cnt.shape[0]):
        s += cnt[y]
        if cnt[y] > mx:
            mx = cnt[y]
    return s - mx


@njit(cache=True, nogil=True)
def _best_side(f, side, tot, fq1, fq2, costs, a, b, scale, min_leaf, depth, inf, buf0, buf1, leaf):
    """Best subtree on one side of root f (side 1: f present, 0: f absent).

    Returns (value, g) with g = -1 for a leaf, exactly as depth2._best_child:
    first g with the smallest split value, and the leaf on ties.
    """
    k = tot.shape[0]
    w_side = 0
    for y in range(k):
        leaf[y] = fq1[f, y] if side == 1 else tot[y] - fq1[f, y]
        w_side += leaf[y]
    leaf_val = scale * _errors_of(leaf)
    if depth == 1:
        return leaf_val, -1
    F = fq1.shape[0]
    best_v = inf
    best_g = 0
    for g in range(F):
        w0 = 0
        w1 = 0
        for y in range(k):
            if side == 1:
                g1 = fq2[y, f, g]                                  # f=1, g=1
                g0 = fq1[f, y] - g1                                # f=1, g=0
            else:
                g1 = fq1[g, y] - fq2[y, f, g]                      # f=0, g=1
                g0 = tot[y] - fq1[f, y] - fq1[g, y] + fq2[y, f, g]  # f=0, g=0
            buf0[y] = g0
            buf1[y] = g1
            w0 += g0
            w1 += g1
        if w0 >= min_leaf and w1 >= min_leaf:
            v = a + b * w_side * costs[g] + scale * (_errors_of(buf0) + _errors_of(buf1))
        else:
            v = inf
        if v < best_v:
            best_v = v
            best_g = g
    if best_v < leaf_val:
        return best_v, best_g
    return leaf_val, -1


@njit(cache=True, nogil=True)
def solve_depth2_kernel(tot, fq1, fq2, costs, a, b, scale, min_leaf, depth, inf, leaf_value):
    """(value, f, left g, right g); f = -1 when the single leaf is optimal.

    Same choices as depth2.solve_depth2: first root f with the smallest value,
    taken only if strictly better than the leaf.
    """
    k = tot.shape[0]
    F = fq1.shape[0]
    W = 0
    for y in range(k):
        W += tot[y]
    buf0 = np.empty(k, dtype=np.int64)
    buf1 = np.empty(k, dtype=np.int64)
    leaf = np.empty(k, dtype=np.int64)
    best_root = inf
    best_f = 0
    best_lg = -1
    best_rg = -1
    for f in range(F):
        w1 = 0
        for y in range(k):
            w1 += fq1[f, y]
        w0 = W - w1
        if w1 < min_leaf or w0 < min_leaf:
            v = inf
            lg = -1
            rg = -1
        else:
            rv, rg = _best_side(f, 1, tot, fq1, fq2, costs, a, b, scale, min_leaf, depth, inf,
                                buf0, buf1, leaf)
            lv, lg = _best_side(f, 0, tot, fq1, fq2, costs, a, b, scale, min_leaf, depth, inf,
                                buf0, buf1, leaf)
            v = a + b * costs[f] * W + lv + rv
        if v < best_root:
            best_root = v
            best_f = f
            best_lg = lg
            best_rg = rg
    if best_root < leaf_value:
        return best_root, best_f, best_lg, best_rg
    return leaf_value, -1, -1, -1


@njit(cache=True, nogil=True)
def class_counts_kernel(C, rows):
    """C[rows].sum(axis=0) without the fancy-indexing copy."""
    k = C.shape[1]
    out = np.zeros(k, dtype=np.int64)
    for t in range(rows.shape[0]):
        r = rows[t]
        for y in range(k):
            out[y] += C[r, y]
    return out


@njit(cache=True, nogil=True)
def subset_sum_kernel(v, rows):
    """v[rows].sum() for an int64 vector v."""
    s = 0
    for t in range(rows.shape[0]):
        s += v[rows[t]]
    return s
