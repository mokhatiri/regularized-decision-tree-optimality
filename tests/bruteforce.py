"""Brute force for tiny instances: enumerate every tree, evaluate J directly.

Deliberately independent of the package: trees are enumerated explicitly (no
dynamic programming, no decomposition lemma), and J is evaluated by walking
each example down the tree in plain Python.  Only trees whose splits are
non-degenerate on the data are enumerated -- a degenerate split has an empty
child and is infeasible for every m >= 1.

With attribute-level costs (`obj.attributes` set) a path pays each attribute
once; this is counted here directly from the path, without the solver's
paid-set bookkeeping.
"""
from __future__ import annotations

import numpy as np

from costtree.objective import SCALE, Objective


class BLeaf:
    __slots__ = ()


class BSplit:
    __slots__ = ("f", "left", "right")

    def __init__(self, f, left, right):
        self.f, self.left, self.right = f, left, right


def enumerate_trees(X, rows, depth):
    """All trees of depth <= depth with non-degenerate splits on `rows`."""
    trees = [BLeaf()]
    if depth == 0 or len(rows) < 2:
        return trees
    for f in range(X.shape[1]):
        right = X[rows, f] == 1
        if right.all() or not right.any():
            continue
        lefts = enumerate_trees(X, rows[~right], depth - 1)
        rights = enumerate_trees(X, rows[right], depth - 1)
        trees += [BSplit(f, L, R) for L in lefts for R in rights]
    return trees


def evaluate(tree, X, y, obj: Objective):
    """J_int of `tree` (leaves predict their majority), or None if infeasible."""
    members = {}
    total_cost = 0
    for i in range(X.shape[0]):
        node, cost, paid = tree, 0, set()
        while isinstance(node, BSplit):
            # attribute-level costs: each attribute is paid once per path
            a = node.f if obj.attributes is None else int(obj.attributes[node.f])
            if a not in paid:
                paid.add(a)
                cost += int(obj.costs[node.f])
            node = node.right if X[i, node.f] == 1 else node.left
        members.setdefault(id(node), []).append(int(y[i]))
        total_cost += cost

    n_splits, leaves, stack = 0, [], [tree]
    while stack:
        nd = stack.pop()
        if isinstance(nd, BSplit):
            n_splits += 1
            stack += [nd.left, nd.right]
        else:
            leaves.append(nd)

    errors = 0
    for lf in leaves:
        labels = members.get(id(lf), [])
        if isinstance(tree, BSplit) and len(labels) < obj.min_leaf:
            return None
        if labels:
            errors += len(labels) - np.bincount(labels).max()
    return SCALE * errors + obj.a * n_splits + obj.b * total_cost


def brute_force_optimum(X, y, depth, obj: Objective) -> int:
    best = None
    for t in enumerate_trees(X, np.arange(X.shape[0]), depth):
        v = evaluate(t, X, y, obj)
        if v is not None and (best is None or v < best):
            best = v
    return best
