"""Zhang & Gionis (2023), Algorithm 1: greedy trees with low expected test cost.

At a node S (a set of merged objects with probabilities p(x)), every unused
test d is scored by

    Z(d) = ( B(d) + E(d) + lambda * D(d) ) / c(d)                     (ZG Eq. 2)

  B(d)  balance     p(S) - p(S^{v*}),  v* = branch with most objects
  E(d)  efficiency  sum_i p(x_i) [f~_i(D'+d) - f~_i(D')] / [1 - f~_i(D')]
                    with f~_i = 1 - (1 - f-bar^p_i)(1 - f^phi_i)        (ZG Sec. 4)
  D(d)  impurity    p(S) h(S) - sum_v p(S^v) h(S^v)     (entropy or Gini)

Following ZG's preprocessing, identical objects are merged, p(x) = count/N, and
each merged object gets its majority label (realisability), which is what the
splitting criterion sees.  Leaves store the *true* class counts, which are used
for predictions.

Stopping: S homogeneous (phi(S) = 0), or p(S) <= theta, or no usable test.
Optional constraints (used for the warm start, derivation Sec. 5):
max_depth and min_leaf (both children must hold >= min_leaf examples).

Vectorised derivation of E (all tests at once):  with a_i = max(p_i, theta),
1 - f-bar^p_i(S) = max(0, p(S) - a_i) / (1 - a_i) and 1 - f^phi_i(S) = phi(S)/phi(X), so

    E(d) = p(S) - sum_v [phi(S^v)/phi(S)] * sum_{i in S^v} p_i max(0, p(S^v)-a_i) / (p(S)-a_i).

`mode='impurity'` gives the classic impurity-reduction greedy (C4.5 with
entropy, CART with Gini), and `mode='cost_impurity'` its cost-benefit variant.

Attribute-level costs (`fit(..., attributes=...)`, derivation Sec. 7): c(d) is
the cost at the node, 0 if d's attribute was already tested on the path.  A
free test has an infinite ratio, so among free tests with a positive numerator
the one with the largest numerator is taken first; only if there is none are
the paid tests ranked by the ratio.  (The 'impurity' mode ignores costs.)

`compat='zg_code'` reproduces two details of the authors' released code that
differ from the paper (derivation Sec. 6): the impurity term is
lambda*p(S)*(h(S) - sum_v p(S^v) h(S^v)), and nodes with <= 2 objects stop.
"""
from __future__ import annotations

import numpy as np

from .data import merge_rows
from .tree import Node, TreeModel


def _entropy(Q: np.ndarray) -> np.ndarray:
    """Entropy (bits) of the class distribution in each row of Q (weights)."""
    tot = Q.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tot > 0, Q / tot, 0.0)
        logp = np.where(p > 0, np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -(p * logp).sum(axis=-1)


def _gini(Q: np.ndarray) -> np.ndarray:
    tot = Q.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tot > 0, Q / tot, 0.0)
    return 1.0 - (p**2).sum(axis=-1)


def _impure_pairs(K: np.ndarray) -> np.ndarray:
    """phi: number of pairs of objects with different labels (K = class counts)."""
    n = K.sum(axis=-1)
    return (n**2 - (K**2).sum(axis=-1)) / 2.0


def _argmax_first(scores: np.ndarray) -> int:
    """First index among numerically tied maxima (stable w.r.t. float noise)."""
    top = np.max(scores)
    tol = 1e-12 * max(1.0, abs(top))
    return int(np.flatnonzero(scores >= top - tol)[0])


class GreedyTree(TreeModel):
    def __init__(self, lam=1.0, criterion="entropy", theta=0.005, mode="zg",
                 max_depth=None, min_leaf=1, min_objects_split=None, compat=None):
        self.lam = lam
        self.criterion = criterion
        self.theta = theta
        self.mode = mode
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.compat = compat
        if min_objects_split is None:
            min_objects_split = 2 if compat == "zg_code" else 1
        self.min_objects_split = min_objects_split

    # ------------------------------------------------------------------
    def fit(self, X, y, costs=None, attributes=None):
        """`attributes`: optional attribute id per test (attribute-level costs)."""
        X = self._as_binary(X)
        y_enc = self._encode_labels(y)
        self._set_costs(X.shape[1], costs)
        self._set_attributes(attributes)
        k = len(self.classes_)
        Xu, Cu = merge_rows(X, y_enc, k)

        self._X = Xu.astype(np.float64)
        self._C = Cu                                       # true class counts
        self._n = Cu.sum(axis=1)                           # examples per object
        self._p = self._n / self._n.sum()                  # p(x)
        self._Y = np.eye(k)[Cu.argmax(axis=1)]             # majority label (one-hot)
        self._phi_X = _impure_pairs(self._Y.sum(axis=0))
        self._h = _entropy if self.criterion == "entropy" else _gini

        n_attr = 0 if self.attributes_ is None else int(self.attributes_.max()) + 1
        self.tree_ = self._grow(np.arange(Xu.shape[0]), np.zeros(Xu.shape[1], bool), 0,
                                np.zeros(n_attr, bool))
        return self

    # ------------------------------------------------------------------
    def _stop(self, idx, depth) -> bool:
        pS = self._p[idx].sum()
        return (pS <= self.theta + 1e-7                                  # ZG: p(S) <= theta
                or _impure_pairs(self._Y[idx].sum(axis=0)) == 0          # homogeneous
                or len(idx) <= self.min_objects_split
                or (self.max_depth is not None and depth >= self.max_depth))

    def _grow(self, idx, used, depth, paid=None) -> Node:
        counts = self._C[idx].sum(axis=0)
        if self._stop(idx, depth):
            return Node(counts=counts)
        Xs = self._X[idx]
        n1 = Xs.sum(axis=0)
        if self.compat == "zg_code":
            # the authors' code also scores tests that do not split S (and, through
            # its impurity term, may pick one: derivation Sec. 6)
            valid = ~used
        else:
            valid = ~used & (n1 > 0) & (n1 < len(idx))                  # non-degenerate
        if self.min_leaf > 1:
            w1 = self._n[idx] @ Xs
            valid &= (w1 >= self.min_leaf) & (self._n[idx].sum() - w1 >= self.min_leaf)
        if not valid.any():
            return Node(counts=counts)

        cost = self.costs_.astype(np.float64)
        free = None
        if self.attributes_ is not None and paid.any():
            free = paid[self.attributes_]
            cost = np.where(free, 0.0, cost)
        if free is not None and self.mode != "impurity" and (valid & free).any():
            num = self._scores(idx, Xs, np.ones_like(cost))   # numerator only
            cand = valid & free & (num > 0)
            if cand.any():
                scores = np.where(cand, num, -np.inf)
            else:
                scores = np.where(valid & ~free, self._scores(idx, Xs, np.where(free, 1.0, cost)),
                                  -np.inf)
                if not np.isfinite(scores).any():          # only useless free tests left
                    scores = np.where(valid, num, -np.inf)
        else:                     # no usable free test: free ones are invalid here
            scores = np.where(valid, self._scores(idx, Xs, np.where(cost > 0, cost, 1.0)),
                              -np.inf)
        f = _argmax_first(scores)
        go_right = Xs[:, f] > 0.5
        used = used.copy()
        used[f] = True
        if paid is not None and paid.size:
            paid = paid.copy()
            paid[self.attributes_[f]] = True
        left = self._grow(idx[~go_right], used, depth + 1, paid)
        right = self._grow(idx[go_right], used, depth + 1, paid)
        # compat mode only: an empty branch predicts like its parent (as in the authors' code)
        for child in (left, right):
            if child.weight == 0:
                child.counts = counts.copy()
        return Node(counts=counts, feature=f, left=left, right=right)

    # ------------------------------------------------------------------
    def _scores(self, idx, Xs, cost=None) -> np.ndarray:
        """Greedy score of every test at node idx (higher is better).
        `cost`: per-test cost at this node (default: the tests' own costs)."""
        ws = self._p[idx]
        pS = ws.sum()
        Ys = self._Y[idx]
        if cost is None:
            cost = self.costs_.astype(np.float64)

        # impurity reduction: p(S)h(S) - sum_v p(S^v)h(S^v)
        Qt = ws @ Ys                                   # class probabilities in S
        Q1 = Xs.T @ (ws[:, None] * Ys)                 # ... in S^{d=1}, for every d
        Q0 = Qt[None, :] - Q1
        P1 = Q1.sum(axis=1)
        P0 = pS - P1
        h = self._h
        D = pS * h(Qt) - P1 * h(Q1) - P0 * h(Q0)
        if self.mode == "impurity":
            return D
        if self.mode == "cost_impurity":
            return D / cost
        assert self.mode == "zg"

        # B: balance
        n1 = Xs.sum(axis=0)
        n0 = len(idx) - n1
        B = pS - np.where(n1 > n0, P1, P0)             # ties -> branch 0 is "largest"

        # E: efficiency (progress of the submodular functions)
        Kt = Ys.sum(axis=0)
        K1 = Xs.T @ Ys
        K0 = Kt[None, :] - K1
        phi_S = _impure_pairs(Kt)
        a = np.maximum(ws, self.theta)
        coef = (ws / (pS - a))[:, None]
        G1 = (coef * np.maximum(0.0, P1[None, :] - a[:, None]) * Xs).sum(axis=0)
        G0 = (coef * np.maximum(0.0, P0[None, :] - a[:, None]) * (1.0 - Xs)).sum(axis=0)
        E = pS - _impure_pairs(K1) / phi_S * G1 - _impure_pairs(K0) / phi_S * G0

        if self.compat == "zg_code":
            # authors' code: ig = h(S) - sum_v p(S^v) h(S^v);  z3 = lam * p(S) * ig
            D = pS * (h(Qt) - P1 * h(Q1) - P0 * h(Q0))
        return (B + E + self.lam * D) / cost
