"""Exact cost-aware optimal decision trees: MurTree-style DP for the objective J.

Recursion (proved in notes/derivation.md, Claim 1):

    J(D, 0) = leaf(D)
    J(D, d) = min{ leaf(D),
                   min_{f : |D(f)|>=m, |D(not f)|>=m}
                       alpha + beta*c(f)*|D| + J(D(not f), d-1) + J(D(f), d-1) }

Search follows MurTree's Algorithms 1-3:
  * cache keyed on (set of merged rows at the node, remaining depth), the
    row set stored as a 128-bit digest (memory, see _Solver._key);
  * upper bounds: a child is searched only for trees that can still beat the
    best tree found so far at its parent;
  * lower bounds (all proved valid for this objective):
      - cheap bound   min{leaf, alpha + beta*c_min*|D| + irreducible errors}
      - cache bound   "no tree <= UB" => J >= UB+1 (exact: J is an integer),
                      refined with MurTree's RLB (Eqs. 15-17)
      - similarity    lb(D_old) - |D_out|*(1 + beta*C_d)   -- ONLY if m == 1
                      or D_new is a subset of D_old (the brief's version is
                      wrong for m >= 2, see derivation Sec. 3a);
  * MurTree's specialised depth-2 solver (costtree.depth2) at depth <= 2, with
    frequency counts of the larger child obtained by subtraction;
  * optional warm start: the J of a *feasible* greedy (EC4.5) tree as initial UB.

Attribute-level costs (`fit(..., attributes=...)`, derivation Sec. 8): a split
on f costs beta*|D|*c(f) only if attr(f) is not yet paid on the path, so every
subproblem is (rows, d, P) with P the set of paid attributes (a bitmask,
reduced to attributes that still have unused tests).  P is part of the cache
key and of the similarity-bound store; the cheap bound uses c_min = 0 when
P is non-empty.  With per-test costs P is always 0 and nothing changes.
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
from threadpoolctl import threadpool_limits

from .data import merge_rows
from .depth2 import _nb, SparseRows, pair_counts, resolve_use_numba, solve_depth2
from .objective import SCALE, Objective
from .tree import Node, TreeModel


class SolveTimeout(RuntimeError):
    """Raised when the time limit is exceeded (the result would not be optimal)."""


@dataclass
class CacheEntry:
    lb: int = 0                    # J(D, d) >= lb
    value: Optional[int] = None    # set when the subproblem is solved exactly
    tree: Optional[Node] = None


class _Solver:
    """Holds the merged data and the caches for one `fit` call."""

    def __init__(self, Xu, Cu, obj: Objective, use_depth2=True, use_bounds=True,
                 use_similarity_lb=True, deadline=None, use_numba=False):
        self.X = Xu
        self.Xf = Xu.astype(np.float64)            # for exact BLAS frequency counts
        self.C = Cu
        self.w = Cu.sum(axis=1)                    # multiplicity of each merged row
        self.irr = self.w - Cu.max(axis=1)         # errors no tree can avoid
        self.obj = obj
        self.c_min = int(obj.costs.min())
        self.use_depth2 = use_depth2
        self.use_bounds = use_bounds
        self.use_similarity_lb = use_similarity_lb
        self.deadline = deadline
        self.cache: dict = {}
        self.similar: dict = {}                    # depth [or (depth, paid)] -> [(rows, lb), ...] (<= 2)
        self.stats = Counter()
        self.use_numba = use_numba
        self.sparse = SparseRows(Xu, Cu) if use_numba else None
        if use_numba:                              # contiguous int64 for the kernels
            self.C = self.sparse.C
            self.irr = np.ascontiguousarray(self.irr, dtype=np.int64)

    def class_counts(self, rows):
        """Class counts of the merged rows `rows` (= C[rows].sum(axis=0))."""
        if self.use_numba:
            return _nb.class_counts_kernel(self.C, rows)
        return self.C[rows].sum(axis=0)

    def pair_counts(self, rows):
        """Depth-2 frequency counts of `rows` (numba or numpy backend)."""
        if self.use_numba:
            return self.sparse.pair_counts(rows)
        return pair_counts(self.Xf, self.C, rows)

    # ------------------------------------------------------------------
    # Lower bounds
    # ------------------------------------------------------------------
    def _cheap_bound(self, rows, counts, paid=0):
        """(leaf value, lower bound on any tree that splits)."""
        leaf_val = self.obj.leaf_value(counts)
        c_min = 0 if paid else self.c_min          # a paid attribute's tests are free
        split_lb = (self.obj.a + self.obj.b * c_min * int(counts.sum())
                    + SCALE * int(_nb.subset_sum_kernel(self.irr, rows) if self.use_numba
                                  else self.irr[rows].sum()))
        return leaf_val, split_lb

    hash_keys = True       # False: raw-bytes keys (tests decode them back into row sets)

    def _key(self, rows, d, paid=0):
        """Cache key of the subproblem (rows, d): a 128-bit BLAKE2b digest of
        the sorted merged-row indices, not the raw bytes.  The raw bytes made
        a depth-5 search on default-credit-sized data pass 8 GB (keys of up to
        168 kB each); a digest is 16 bytes, and a collision (probability about
        k^2 / 2^129 for k cached subproblems) is negligible.
        With attribute-level costs the paid-attribute bitmask is appended
        when non-empty (so per-test keys are unchanged)."""
        rk = rows.tobytes() if not self.hash_keys else \
            hashlib.blake2b(rows.tobytes(), digest_size=16).digest()
        return (rk, d) if not paid else (rk, d, paid)

    def lower_bound(self, rows, d, paid=0) -> int:
        """Best known lower bound on J(rows, d, paid) (cached, else the cheap bound)."""
        entry = self.cache.get(self._key(rows, d, paid))
        if entry is not None:
            return entry.lb
        if not self.use_bounds:
            return 0
        leaf_val, split_lb = self._cheap_bound(rows, self.class_counts(rows), paid)
        return min(leaf_val, split_lb)

    def _similarity_lb(self, rows, d, paid=0) -> int:
        """Corrected similarity bound (derivation Sec. 3a); only against
        datasets solved with the same paid-attribute set."""
        best = 0
        cost_per_out = SCALE + self.obj.b * self.obj.max_path_cost(d)
        for old_rows, old_lb in self.similar.get(d if not paid else (d, paid), ()):
            if self.obj.min_leaf > 1 and np.setdiff1d(rows, old_rows, assume_unique=True).size:
                continue                     # D_in non-empty: bound invalid for m >= 2
            out = np.setdiff1d(old_rows, rows, assume_unique=True)
            best = max(best, old_lb - int(self.w[out].sum()) * cost_per_out)
        return best

    def _remember_for_similarity(self, rows, d, lb, paid=0):
        """Keep two datasets per (depth, paid); replace the most similar one (MurTree 4.4)."""
        store = self.similar.setdefault(d if not paid else (d, paid), [])
        if len(store) < 2:
            store.append((rows, lb))
            return
        dist = [np.setxor1d(rows, old, assume_unique=True).size for old, _ in store]
        store[int(np.argmin(dist))] = (rows, lb)

    # ------------------------------------------------------------------
    # Main recursion (MurTree Algorithm 1)
    # ------------------------------------------------------------------
    def solve(self, rows: np.ndarray, d: int, ub: int, counts_fn=None, paid: int = 0):
        """Optimal (J, tree) for `rows` with depth <= d if J <= ub, else None.

        `paid`: attributes already paid on the path (attribute-level costs).

        Side effect: records the optimum, or a lower bound, in the cache.
        `counts_fn` optionally supplies the depth-2 frequency counts cheaply.
        """
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise SolveTimeout
        self.stats["calls"] += 1
        counts = self.class_counts(rows)
        leaf_val = self.obj.leaf_value(counts)
        if d == 0 or counts.sum() < 2 * self.obj.min_leaf:          # cannot split
            return (leaf_val, Node(counts=counts)) if leaf_val <= ub else None

        key = self._key(rows, d, paid)
        entry = self.cache.get(key)
        if entry is not None and entry.value is not None:            # solved before
            self.stats["cache_hits"] += 1
            return (entry.value, entry.tree) if entry.value <= ub else None
        lb = entry.lb if entry is not None else 0

        use_d2 = d <= 2 and self.use_depth2
        if self.use_bounds:
            leaf_val, split_lb = self._cheap_bound(rows, counts, paid)
            if leaf_val <= split_lb:                                   # leaf is optimal
                self.cache[key] = CacheEntry(lb=leaf_val, value=leaf_val, tree=Node(counts=counts))
                return (leaf_val, Node(counts=counts)) if leaf_val <= ub else None
            lb = max(lb, min(leaf_val, split_lb))
            if self.use_similarity_lb and not use_d2:
                sim = self._similarity_lb(rows, d, paid)
                if sim > lb:
                    self.stats["similarity_improved"] += 1
                    lb = sim
            if lb > ub:
                self.stats["pruned_by_lb"] += 1
                self.cache[key] = CacheEntry(lb=lb)
                return None

        if use_d2:                                                     # MurTree Sec. 4.3
            self.stats["depth2_calls"] += 1
            pc = counts_fn() if counts_fn is not None else self.pair_counts(rows)
            value, tree = solve_depth2(pc, d, self.obj, self.use_numba, paid)
            self.cache[key] = CacheEntry(lb=value, value=value, tree=tree)
            return (value, tree) if value <= ub else None

        return self._general(rows, d, ub, lb, leaf_val, counts, key, paid)

    # ------------------------------------------------------------------
    # General case (MurTree Algorithms 2 and 3)
    # ------------------------------------------------------------------
    def _general(self, rows, d, ub, lb, leaf_val, counts, key, paid=0):
        obj = self.obj
        W = int(counts.sum())
        Xs = self.X[rows]
        # right_counts[f] = class counts of D(f)  (exact: BLAS on integer-valued floats)
        if self.use_numba:
            right_counts = self.sparse.feature_class_counts(rows)
        else:
            right_counts = np.rint(self.Xf[rows].T @ self.C[rows].astype(np.float64)).astype(np.int64)
        right_w = right_counts.sum(axis=1)

        best_val, best_tree = leaf_val, Node(counts=counts)        # a leaf is always feasible
        rlb = None                                                  # refined lower bound (Eq. 16)
        lazy_parent = _LazyCounts(lambda: self.pair_counts(rows))
        child_d2 = self.use_depth2 and d - 1 in (1, 2)

        for f in range(Xs.shape[1]):
            if best_val <= lb:                     # provably optimal already
                break
            wR, wL = int(right_w[f]), W - int(right_w[f])
            if wR < obj.min_leaf or wL < obj.min_leaf:
                continue
            go_right = Xs[:, f].astype(bool)
            rows_R, rows_L = rows[go_right], rows[~go_right]
            base = obj.split_overhead(f, W, paid)
            below = obj.pay(paid, f)                 # paid set of both children
            budget = min(ub, best_val - 1) - base   # children must sum to <= budget

            # frequency counts for depth-2 children: compute the smaller, subtract
            cnt_fn = {}
            if child_d2:
                small_is_R = wR <= wL
                small = rows_R if small_is_R else rows_L
                small_cnt = _LazyCounts(lambda s=small: self.pair_counts(s))
                big_cnt = _LazyCounts(lambda sc=small_cnt: lazy_parent() - sc())
                cnt_fn = {True: small_cnt, False: big_cnt} if small_is_R else {True: big_cnt, False: small_cnt}

            lb_R, lb_L = self.lower_bound(rows_R, d - 1, below), self.lower_bound(rows_L, d - 1, below)
            if lb_R + lb_L > budget:
                rlb = _min(rlb, base + lb_R + lb_L)
                continue

            # dynamic ordering (MurTree 4.6): child with more leaf errors first
            err_R = Objective.leaf_errors(right_counts[f])
            err_L = Objective.leaf_errors(counts - right_counts[f])
            first_is_R = err_R >= err_L
            order = [(rows_R, True), (rows_L, False)] if first_is_R else [(rows_L, False), (rows_R, True)]
            (r1, s1), (r2, s2) = order
            lb2 = lb_L if first_is_R else lb_R

            res1 = self.solve(r1, d - 1, budget - lb2, cnt_fn.get(s1), below)
            if res1 is None:
                rlb = _min(rlb, base + self.lower_bound(r1, d - 1, below) + lb2)
                continue
            res2 = self.solve(r2, d - 1, budget - res1[0], cnt_fn.get(s2), below)
            if res2 is None:
                rlb = _min(rlb, base + res1[0] + self.lower_bound(r2, d - 1, below))
                continue

            best_val = base + res1[0] + res2[0]
            t_R, t_L = (res1[1], res2[1]) if s1 else (res2[1], res1[1])
            best_tree = Node(counts=counts, feature=f, left=t_L, right=t_R)

        if best_val <= ub:                                          # Scenario 1: solved
            self.cache[key] = CacheEntry(lb=best_val, value=best_val, tree=best_tree)
            self._remember(rows, d, best_val, paid)
            return best_val, best_tree

        # Scenario 2: no tree <= ub.  J > ub, hence J >= ub + 1 (integers);
        # refined: J >= min(leaf, RLB) where RLB covers every feasible split.
        if self.use_bounds:
            new_lb = max(lb, ub + 1, min(leaf_val, rlb) if rlb is not None else leaf_val)
            self.cache[key] = CacheEntry(lb=new_lb)
            self._remember(rows, d, new_lb, paid)
        return None

    def _remember(self, rows, d, lb, paid=0):
        """Called after a general-case node is fully explored (MurTree Alg. 2, l. 29)."""
        if self.use_bounds and self.use_similarity_lb:
            self._remember_for_similarity(rows, d, lb, paid)


class _LazyCounts:
    """Compute a value on first use, then reuse it."""

    def __init__(self, fn):
        self.fn, self.value = fn, None

    def __call__(self):
        if self.value is None:
            self.value = self.fn()
        return self.value


def _min(a, b):
    return b if a is None else min(a, b)


# ----------------------------------------------------------------------
# Public model
# ----------------------------------------------------------------------
class OptimalTree(TreeModel):
    """Exact minimiser of J over trees of depth <= max_depth with leaves >= min_leaf.

    Parameters
    ----------
    max_depth, alpha, beta, min_leaf : the problem (d, alpha, beta, m).
    use_depth2         : MurTree's specialised depth-2 solver.
    use_bounds         : cheap / cache / refined lower bounds.
    use_similarity_lb  : corrected similarity lower bound (needs use_bounds).
    warm_start         : initial upper bound = smallest J among feasible greedy
                         trees (GreedyTree with the same depth / min_leaf, one
                         per lambda in `warm_start_lams`; derivation Sec. 5).
    greedy_params      : extra kwargs for those GreedyTrees (e.g. criterion).
    time_limit         : seconds; raises SolveTimeout when exceeded.
    use_numba          : depth-2 solver backend.  None (default) = numba if it is
                         installed and COSTTREE_NUMBA != "0"; False = pure numpy.
                         Both give the same J and the same tree (tests/test_numba.py).
    """

    def __init__(self, max_depth=3, alpha=0.0, beta=0.0, min_leaf=1,
                 use_depth2=True, use_bounds=True, use_similarity_lb=True,
                 warm_start=False, warm_start_lams=(0.0, 1.0, 10.0, 100.0),
                 greedy_params=None, time_limit=None, use_numba=None):
        self.max_depth = max_depth
        self.alpha = alpha
        self.beta = beta
        self.min_leaf = min_leaf
        self.use_depth2 = use_depth2
        self.use_bounds = use_bounds
        self.use_similarity_lb = use_similarity_lb
        self.warm_start = warm_start
        self.warm_start_lams = warm_start_lams
        self.greedy_params = greedy_params or {}
        self.time_limit = time_limit
        self.use_numba = use_numba

    def fit(self, X, y, costs=None, upper_bound: Optional[int] = None, attributes=None):
        """`upper_bound` (integer J units) must be the J of some feasible tree.

        `attributes`: optional attribute id of each binary test, for
        attribute-level costs (each attribute paid once per path; `costs`
        must then be equal within an attribute).  None = per-test costs.
        """
        t0 = time.perf_counter()
        X = self._as_binary(X)
        y_enc = self._encode_labels(y)
        self._set_costs(X.shape[1], costs)
        self._set_attributes(attributes)
        obj = Objective(self.alpha, self.beta, self.min_leaf, self.costs_, self.attributes_)
        self.objective_function_ = obj
        Xu, Cu = merge_rows(X, y_enc, len(self.classes_))

        self.use_numba_ = resolve_use_numba(self.use_numba)
        solver = _Solver(Xu, Cu, obj, self.use_depth2, self.use_bounds, self.use_similarity_lb,
                         deadline=None if self.time_limit is None else t0 + self.time_limit,
                         use_numba=self.use_numba_)
        rows = np.arange(Xu.shape[0], dtype=np.int32)      # int32: smaller cache keys
        ub = obj.leaf_value(Cu.sum(axis=0))                 # a single leaf is feasible
        self.warm_start_value_ = None
        if self.warm_start:
            from .greedy import GreedyTree
            for lam in self.warm_start_lams:
                g = GreedyTree(lam=lam, max_depth=self.max_depth, min_leaf=self.min_leaf,
                               theta=0.0, **self.greedy_params).fit(X, y, self.costs_,
                                                                    attributes=self.attributes_)
                value, pruned = obj.prune(g.tree_)          # J-optimal pruning
                assert obj.evaluate(pruned, X, y_enc) == value, "pruned greedy tree must be feasible"
                if self.warm_start_value_ is None or value < self.warm_start_value_:
                    self.warm_start_value_ = value
            ub = min(ub, self.warm_start_value_)
        if upper_bound is not None:
            ub = min(ub, int(upper_bound))
        self.warm_start_time_ = time.perf_counter() - t0

        # The search runs thousands of small matrix products (frequency counts).
        # With all 16 OpenBLAS threads they are 10-20x slower than with one
        # (thread start-up dominates; bank-marketing depth 3: 20 s vs 2.8 s), and
        # parallel experiments oversubscribe the cores.  4 threads were at most
        # ~25% faster than 1 standalone, so 1 is the robust choice.
        with threadpool_limits(limits=1, user_api="blas"):
            result = solver.solve(rows, self.max_depth, ub)
        assert result is not None, "the initial upper bound must be achievable"
        self.objective_int_, self.tree_ = result
        self.objective_ = obj.to_float(self.objective_int_)
        self.stats_ = dict(solver.stats)
        self.fit_time_ = time.perf_counter() - t0
        return self
