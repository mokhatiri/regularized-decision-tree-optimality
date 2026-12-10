"""Shared binary decision-tree structure and the common model interface.

Every model in this package (greedy, optimal, hybrid, CART wrapper) stores its
result as a tree of `Node` objects over *binary* features:

    left  child  <-  feature == 0
    right child  <-  feature == 1

and inherits `fit`-independent utilities from `TreeModel`:
`predict`, `predict_proba`, `expected_cost(X)`, `n_nodes`, `n_splits`, `depth`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Node:
    """A tree node. `counts[y]` = number of training examples of class y here."""

    counts: np.ndarray
    feature: Optional[int] = None
    left: Optional["Node"] = None   # examples with feature == 0
    right: Optional["Node"] = None  # examples with feature == 1

    @property
    def is_leaf(self) -> bool:
        return self.feature is None

    @property
    def label(self) -> int:
        return int(np.argmax(self.counts))

    @property
    def weight(self) -> int:
        return int(self.counts.sum())


def leaf(counts) -> Node:
    return Node(counts=np.asarray(counts, dtype=np.int64))


# --------------------------------------------------------------------------
# Structural statistics
# --------------------------------------------------------------------------
def count_splits(node: Node) -> int:
    if node.is_leaf:
        return 0
    return 1 + count_splits(node.left) + count_splits(node.right)


def tree_depth(node: Node) -> int:
    if node.is_leaf:
        return 0
    return 1 + max(tree_depth(node.left), tree_depth(node.right))


def iter_nodes(node: Node, depth: int = 0):
    """Yield (node, depth) in pre-order."""
    yield node, depth
    if not node.is_leaf:
        yield from iter_nodes(node.left, depth + 1)
        yield from iter_nodes(node.right, depth + 1)


# --------------------------------------------------------------------------
# Routing examples through a tree
# --------------------------------------------------------------------------
def route(node: Node, X: np.ndarray, rows: Optional[np.ndarray] = None):
    """Yield (leaf, row_indices, path_features) for every leaf of the tree.

    Vectorised: each internal node splits an index array once.
    """
    if rows is None:
        rows = np.arange(X.shape[0])
    stack = [(node, rows, ())]
    while stack:
        nd, r, path = stack.pop()
        if nd.is_leaf:
            yield nd, r, path
            continue
        go_right = X[r, nd.feature].astype(bool)
        stack.append((nd.left, r[~go_right], path + (nd.feature,)))
        stack.append((nd.right, r[go_right], path + (nd.feature,)))


def path_costs(node: Node, X: np.ndarray, costs: np.ndarray, attributes=None) -> np.ndarray:
    """c(T, x) for every row of X: the sum of the costs of the tests on x's path.

    With `attributes` (attribute id of each test), each attribute is paid once
    per path: the sum runs over the distinct attributes on the path.
    """
    out = np.zeros(X.shape[0], dtype=np.float64)
    for _, r, path in route(node, X):
        if attributes is None:
            out[r] = float(sum(costs[f] for f in path))
        else:
            first = {}
            for f in path:
                first.setdefault(int(attributes[f]), f)
            out[r] = float(sum(costs[f] for f in first.values()))
    return out


def refit_counts(node: Node, X: np.ndarray, y: np.ndarray, n_classes: int) -> Node:
    """Recompute `counts` of every node from data (used for converted trees)."""

    def rec(nd: Node, r: np.ndarray) -> Node:
        counts = np.bincount(y[r], minlength=n_classes).astype(np.int64)
        if nd.is_leaf:
            return Node(counts=counts)
        go_right = X[r, nd.feature].astype(bool)
        return Node(counts=counts, feature=nd.feature,
                    left=rec(nd.left, r[~go_right]), right=rec(nd.right, r[go_right]))

    return rec(node, np.arange(X.shape[0]))


# --------------------------------------------------------------------------
# Common model interface
# --------------------------------------------------------------------------
class TreeModel:
    """Base class: subclasses must set `tree_`, `costs_`, `classes_` in `fit`."""

    tree_: Node
    costs_: np.ndarray
    classes_: np.ndarray
    attributes_: Optional[np.ndarray] = None   # attribute-level costs, if set

    # -- helpers for subclasses ------------------------------------------
    def _encode_labels(self, y) -> np.ndarray:
        self.classes_, y_enc = np.unique(np.asarray(y), return_inverse=True)
        return y_enc.astype(np.int64)

    @staticmethod
    def _as_binary(X) -> np.ndarray:
        X = np.asarray(X)
        if X.dtype != np.uint8:
            X = X.astype(np.uint8)
        return X

    def _set_costs(self, n_features: int, costs) -> None:
        if costs is None:
            costs = np.ones(n_features, dtype=np.int64)
        costs = np.asarray(costs)
        if costs.shape != (n_features,):
            raise ValueError("costs must have one entry per binary feature")
        if np.any(costs <= 0) or np.any(costs != np.round(costs)):
            raise ValueError("costs must be positive integers")
        self.costs_ = costs.astype(np.int64)

    def _set_attributes(self, attributes) -> None:
        """Attribute id of each test (attribute-level costs), or None."""
        if attributes is None:
            self.attributes_ = None
            return
        from .objective import check_attributes
        self.attributes_ = check_attributes(attributes, self.costs_)

    # -- public API ---------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        X = self._as_binary(X)
        k = len(self.classes_)
        out = np.zeros((X.shape[0], k))
        for nd, r, _ in route(self.tree_, X):
            tot = nd.counts.sum()
            out[r] = nd.counts / tot if tot > 0 else 1.0 / k
        return out

    def predict(self, X) -> np.ndarray:
        X = self._as_binary(X)
        out = np.empty(X.shape[0], dtype=np.int64)
        for nd, r, _ in route(self.tree_, X):
            out[r] = nd.label
        return self.classes_[out]

    def expected_cost(self, X) -> float:
        """Average over the rows of X of the total test cost on their path
        (= ZG's expected cost under the empirical distribution of X).  With
        attribute-level costs, each attribute is paid once per path."""
        X = self._as_binary(X)
        return float(path_costs(self.tree_, X, self.costs_, self.attributes_).mean())

    @property
    def n_splits(self) -> int:
        return count_splits(self.tree_)

    @property
    def n_nodes(self) -> int:
        """Total number of nodes (split nodes + leaves)."""
        return 2 * self.n_splits + 1

    @property
    def depth(self) -> int:
        return tree_depth(self.tree_)
