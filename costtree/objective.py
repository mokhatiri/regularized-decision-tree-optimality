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

Attribute-level costs (optional, `attributes` given; notes/derivation.md Sec. 7).
`attributes[f]` is the original attribute of binary test f (all one-hot / k-means
bins of one column share an id), and `costs[f]` is that attribute's cost (equal
for all its tests).  A path then pays each attribute once: c(T, x) is the sum of
the costs of the *distinct* attributes on x's path.  A split's charge depends on
the set P of attributes already paid on the path above it, carried as a bitmask:

    split_overhead(f, |D|, P) = alpha + beta * |D| * (0 if attr(f) in P else c(f))

Only attributes with >= 2 tests can ever be used again below, so P is kept
reduced to those (`pay`).  With `attributes=None`, or every attribute a single
test, P is always 0 and everything is exactly the per-test objective.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .tree import Node, route

SCALE = 10**6


@dataclass
class Objective:
    alpha: float = 0.0
    beta: float = 0.0
    min_leaf: int = 1
    costs: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.int64))
    attributes: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must be non-negative")
        if self.min_leaf < 1:
            raise ValueError("min_leaf must be >= 1 (m = 0 would allow empty children)")
        self.costs = np.asarray(self.costs, dtype=np.int64)
        self.a = int(round(self.alpha * SCALE))   # integer split penalty
        self.b = int(round(self.beta * SCALE))    # integer per-example-per-cost penalty
        self.attr_mode = self.attributes is not None
        if self.attr_mode:
            self.attributes = check_attributes(self.attributes, self.costs)
            attr = self.attributes
            sizes = np.bincount(attr)
            # bit of each test's attribute, and the attributes that can be reused
            self.attr_bit = [1 << int(a) for a in attr]
            self.reusable = sum(1 << int(a) for a in np.flatnonzero(sizes >= 2))
        else:
            self.attr_bit = None
            self.reusable = 0
        self.attr_mode = self.attr_mode and self.reusable != 0

    # -- attribute-level costs ----------------------------------------------
    def pay(self, paid: int, feature: int) -> int:
        """Paid-attribute set below a split on `feature`, reduced to the
        attributes that still have other tests (0 in per-test mode)."""
        if not self.attr_mode:
            return 0
        return (paid | self.attr_bit[feature]) & self.reusable

    def feature_cost(self, feature: int, paid: int = 0) -> int:
        if paid and paid & self.attr_bit[feature]:
            return 0
        return int(self.costs[feature])

    def effective_costs(self, paid: int = 0) -> np.ndarray:
        """Cost of every test at a node whose path has paid the set `paid`."""
        if not paid:
            return self.costs
        free = np.array([bool(paid & bit) for bit in self.attr_bit])
        return np.where(free, 0, self.costs)

    def child_costs(self, paid: int = 0) -> np.ndarray:
        """(F, F) matrix: cost of test g directly below a split on f, i.e.
        effective cost with attr(f) also paid (used by the depth-2 solver)."""
        eff = self.effective_costs(paid)
        mat = np.broadcast_to(eff, (len(eff), len(eff))).copy()
        if self.attr_mode:
            attr = self.attributes
            mat[attr[:, None] == attr[None, :]] = 0
        return mat

    def path_cost(self, path) -> int:
        """Cost of a root-to-leaf path given as a sequence of tests."""
        if self.attributes is None:
            return int(sum(int(self.costs[f]) for f in path))
        seen, total = set(), 0
        for f in path:
            a = int(self.attributes[f])
            if a not in seen:
                seen.add(a)
                total += int(self.costs[f])
        return total

    # -- building blocks used by the solvers -------------------------------
    @staticmethod
    def leaf_errors(counts) -> int:
        counts = np.asarray(counts)
        return int(counts.sum() - counts.max()) if counts.size else 0

    def leaf_value(self, counts) -> int:
        return SCALE * self.leaf_errors(counts)

    def split_overhead(self, feature: int, weight: int, paid: int = 0) -> int:
        """alpha + beta * c(f) * |D|: what a split on `feature` costs at a node
        with `weight` examples, before anything is paid inside the children.
        With attribute-level costs, c(f) = 0 if attr(f) is in `paid`."""
        return self.a + self.b * self.feature_cost(feature, paid) * int(weight)

    def max_path_cost(self, depth: int) -> int:
        """C_d: largest possible cost of a root-to-leaf path of a depth-d tree
        (paths never repeat a test), i.e. the sum of the d largest costs.
        Also an upper bound with attribute-level costs (a path then pays at
        most its distinct attributes, each at most once)."""
        return int(np.sort(self.costs)[::-1][:depth].sum())

    def to_float(self, value_int: int) -> float:
        return value_int / SCALE

    # -- J-optimal pruning of a given tree ----------------------------------
    def prune(self, tree: Node, paid: int = 0):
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
        below = self.pay(paid, tree.feature)
        vl, tl = self.prune(tree.left, below)
        vr, tr = self.prune(tree.right, below)
        split_val = self.split_overhead(tree.feature, tree.weight, paid) + vl + vr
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
            total_cost += len(r) * self.path_cost(path)
        return SCALE * errors + self.a * n_splits + self.b * total_cost


def check_attributes(attributes, costs) -> np.ndarray:
    """Validate an attribute map: one non-negative int per test, and the same
    cost for every test of an attribute.  Returns it as an int64 array."""
    attr = np.asarray(attributes)
    costs = np.asarray(costs)
    if attr.shape != costs.shape:
        raise ValueError("attributes must have one entry per binary feature")
    if attr.size and (np.any(attr < 0) or np.any(attr != np.round(attr))):
        raise ValueError("attribute ids must be non-negative integers")
    attr = attr.astype(np.int64)
    for a in np.unique(attr):
        if np.unique(costs[attr == a]).size > 1:
            raise ValueError(f"tests of attribute {a} have different costs")
    return attr
