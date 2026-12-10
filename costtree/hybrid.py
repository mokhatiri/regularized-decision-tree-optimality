"""Part 3: greedy top, exact bottom.

1. Grow Zhang & Gionis' greedy tree T_G to completion (theta stopping rule).
2. For every *internal* node S_j of T_G at depth `top_depth` (the frontier),
   solve the depth <= `exact_depth` problem on S_j's training data exactly (J).
3. Replace the greedy subtree T_G(S_j) by the exact tree T_E(S_j) iff
       J(T_E; S_j) < J(T_G(S_j); S_j)            (it is better for our objective)
   and C(T_E; S_j) <= (1+eps) * C(T_G(S_j); S_j)  (cost grows by <= 1+eps)
   where C(T; S) = sum_{x in S} c(T, x) is the cost paid inside the subtree.

Guarantee (derivation Sec. 4): on the training distribution,
    c(T_H) <= c(T_G) + eps * sum_j C(T_G(S_j)) / N  <=  (1+eps) c(T_G),
hence c(T_H) <= (1+eps) O(log n) C*_NGI by ZG's Theorem 1 -- a bound on cost
only: T_H's leaves need not be pure, so T_H is not an NGI solution.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .greedy import GreedyTree
from .objective import Objective
from .optimal import OptimalTree
from .tree import Node, TreeModel, path_costs


class HybridTree(TreeModel):
    def __init__(self, top_depth=2, exact_depth=3, alpha=0.0, beta=0.0, min_leaf=1,
                 epsilon=0.1, lam=1.0, criterion="entropy", theta=0.005,
                 time_limit=None):
        self.top_depth = top_depth
        self.exact_depth = exact_depth
        self.alpha = alpha
        self.beta = beta
        self.min_leaf = min_leaf
        self.epsilon = epsilon
        self.lam = lam
        self.criterion = criterion
        self.theta = theta
        self.time_limit = time_limit

    def fit(self, X, y, costs=None, greedy: GreedyTree | None = None):
        """`greedy`: an already fitted full GreedyTree on the same data (optional).

        Per-test costs only: with attribute-level costs the frontier subtrees
        would need the paid-attribute set of their path (not implemented)."""
        if greedy is not None and getattr(greedy, "attributes_", None) is not None:
            raise NotImplementedError("HybridTree does not support attribute-level costs yet")
        t0 = time.perf_counter()
        X = self._as_binary(X)
        y_enc = self._encode_labels(y)
        self._set_costs(X.shape[1], costs)
        obj = Objective(self.alpha, self.beta, self.min_leaf, self.costs_)

        if greedy is None:
            greedy = GreedyTree(lam=self.lam, criterion=self.criterion,
                                theta=self.theta).fit(X, y, self.costs_)
        self.greedy_ = greedy
        tree = copy.deepcopy(greedy.tree_)

        self.replacements_ = []        # one record per frontier node
        for parent, side, rows in self._frontier(tree, X):
            sub_g = getattr(parent, side) if parent is not None else tree
            Xs, ys = X[rows], y_enc[rows]
            J_g = obj.evaluate(sub_g, Xs, ys, check_feasible=False)
            C_g = path_costs(sub_g, Xs, self.costs_).sum()

            exact = OptimalTree(max_depth=self.exact_depth, alpha=self.alpha, beta=self.beta,
                                min_leaf=self.min_leaf, time_limit=self.time_limit)
            exact.fit(Xs, self.classes_[ys], self.costs_)
            sub_e = _relabel(exact.tree_, exact.classes_, self.classes_)
            J_e = exact.objective_int_
            C_e = path_costs(sub_e, Xs, self.costs_).sum()

            accept = J_e < J_g and C_e <= (1 + self.epsilon) * C_g
            if accept:
                if parent is None:
                    tree = sub_e
                else:
                    setattr(parent, side, sub_e)
            self.replacements_.append(dict(n=len(rows), J_greedy=J_g, J_exact=J_e,
                                           C_greedy=float(C_g), C_exact=float(C_e),
                                           accepted=bool(accept)))
        self.tree_ = tree
        self.fit_time_ = time.perf_counter() - t0
        return self

    def _frontier(self, tree: Node, X: np.ndarray):
        """(parent, 'left'/'right', training rows) of every internal node at
        depth `top_depth` of the greedy tree (parent None if top_depth == 0)."""
        out = []
        stack = [(tree, None, None, np.arange(X.shape[0]), 0)]
        while stack:
            nd, parent, side, rows, depth = stack.pop()
            if nd.is_leaf:
                continue
            if depth == self.top_depth:
                out.append((parent, side, rows))
                continue
            go_right = X[rows, nd.feature].astype(bool)
            stack.append((nd.left, nd, "left", rows[~go_right], depth + 1))
            stack.append((nd.right, nd, "right", rows[go_right], depth + 1))
        return out


def _relabel(node: Node, sub_classes, all_classes) -> Node:
    """Re-index class counts of a subtree fitted on a subset of the classes."""
    pos = np.searchsorted(all_classes, sub_classes)

    def rec(nd):
        counts = np.zeros(len(all_classes), dtype=np.int64)
        counts[pos] = nd.counts
        if nd.is_leaf:
            return Node(counts=counts)
        return Node(counts=counts, feature=nd.feature, left=rec(nd.left), right=rec(nd.right))

    return rec(node)
