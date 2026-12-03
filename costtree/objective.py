"""The cost-aware objective J, evaluated exactly in integer units.

    J(T) = sum_x [ 1{T misclassifies x} + beta * c(T, x) ]  +  alpha * #splits

subject to depth <= d and every split having both children with >= m examples.

Why integers (see notes/derivation.md, Sec. 3b): MurTree's cache lower bound
"no tree with value <= UB exists  =>  J >= UB + 1" is only correct when J is
integral.  We therefore multiply everything by SCALE = 10**6 and round alpha and
beta to that resolution:

    J_int = SCALE*errors + round(SCALE*alpha)*#splits + round(SCALE*beta)*sum_x c(T,x)

All quantities (example counts, test costs) are integers, so J_int is exact and
`J > UB  =>  J >= UB + 1` holds.  `to_float` converts back for reporting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tree import Node, route

SCALE = 10**6


@dataclass
class Objective:
    alpha: float = 0.0
    beta: float = 0.0
    min_leaf: int = 1
    costs: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.int64))

    def __post_init__(self):
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must be non-negative")
        if self.min_leaf < 1:
            raise ValueError("min_leaf must be >= 1 (m = 0 would allow empty children)")
        self.costs = np.asarray(self.costs, dtype=np.int64)
        self.a = int(round(self.alpha * SCALE))   # integer split penalty
        self.b = int(round(self.beta * SCALE))    # integer per-example-per-cost penalty

    # -- building blocks used by the solvers -------------------------------
    @staticmethod
    def leaf_errors(counts) -> int:
        counts = np.asarray(counts)
        return int(counts.sum() - counts.max()) if counts.size else 0

    def leaf_value(self, counts) -> int:
        return SCALE * self.leaf_errors(counts)

    def split_overhead(self, feature: int, weight: int) -> int:
        """alpha + beta * c(f) * |D|: what a split on `feature` costs at a node
        with `weight` examples, before anything is paid inside the children."""
        return self.a + self.b * int(self.costs[feature]) * int(weight)

    def max_path_cost(self, depth: int) -> int:
        """C_d: largest possible cost of a root-to-leaf path of a depth-d tree
        (paths never repeat a test), i.e. the sum of the d largest costs."""
        return int(np.sort(self.costs)[::-1][:depth].sum())

    def to_float(self, value_int: int) -> float:
        return value_int / SCALE

    # -- J-optimal pruning of a given tree ----------------------------------
    def prune(self, tree: Node):
        """Best J obtainable by collapsing subtrees of `tree` into leaves.

        Bottom-up, using the decomposition lemma (derivation Sec. 1.1):
        J(node) = min{ leaf(node), alpha + beta*c(f)*|node| + J(left) + J(right) }.
        Collapsing only enlarges leaves and reduces depth, so a feasible tree stays
        feasible.  Uses the training counts stored in the nodes.
        Returns (J_int, pruned tree).
        """
        leaf_val = self.leaf_value(tree.counts)
        if tree.is_leaf:
            return leaf_val, Node(counts=tree.counts)
        vl, tl = self.prune(tree.left)
        vr, tr = self.prune(tree.right)
        split_val = self.split_overhead(tree.feature, tree.weight) + vl + vr
        if leaf_val <= split_val:
            return leaf_val, Node(counts=tree.counts)
        return split_val, Node(counts=tree.counts, feature=tree.feature, left=tl, right=tr)

    # -- independent evaluation of a given tree -----------------------------
    def evaluate(self, tree: Node, X: np.ndarray, y: np.ndarray,
                 check_feasible: bool = True) -> int:
        """J_int of `tree` on (X, y), computed directly by routing every example.

        Leaf predictions are the leaves' stored labels.  Used by the tests as an
        evaluator independent of the dynamic programme, and by the hybrid.
        Returns None if `check_feasible` and some leaf (other than a root leaf)
        has fewer than `min_leaf` examples.
        """
        errors = 0
        total_cost = 0
        n_splits = 0
        stack = [tree]
        while stack:
            nd = stack.pop()
            if not nd.is_leaf:
                n_splits += 1
                stack += [nd.left, nd.right]
        for nd, r, path in route(tree, X):
            if check_feasible and not tree.is_leaf and len(r) < self.min_leaf:
                return None
            errors += int(np.sum(y[r] != nd.label))
            total_cost += len(r) * int(sum(int(self.costs[f]) for f in path))
        return SCALE * errors + self.a * n_splits + self.b * total_cost
