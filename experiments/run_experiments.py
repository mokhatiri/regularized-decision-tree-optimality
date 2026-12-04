"""Phase 2 driver: fit every method on every (dataset, seed, cost setting).

    python experiments/run_experiments.py --jobs 3          # everything
    python experiments/run_experiments.py --only ablation   # one study

One task = (study/method, dataset, seed, cost setting).  Each task writes
results/raw/<method>/<dataset>_<costs>_s<seed>.csv with one row per
hyper-parameter configuration (validation AND test metrics), so selection
happens afterwards (analyze.py) and an interrupted run resumes where it stopped.

Methods
  cart           sklearn CART (Gini), max_depth x ccp_alpha
  c45            C4.5-style greedy (entropy information gain, theta stop), max_depth
  ec45           Zhang & Gionis EC4.5 (entropy), lambda sweep, full depth
  optimal_plain  exact DP, errors only (alpha = beta = 0, m = 1), d in {2,3,4}
  optimal_cost   exact DP for J (ours), d x beta x alpha x m
  hybrid         ours: EC4.5 (tuned lambda) top + exact depth-3 bottom
Studies (seed 0 only)
  warmstart      exact DP with vs without the greedy upper bound (runtime)
  ablation       solver components on/off (runtime)
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from costtree import CARTTree, GreedyTree, HybridTree, OptimalTree, SolveTimeout  # noqa: E402
from costtree.data import load_split  # noqa: E402
from experiments.common import (ALPHA_FRACS, BETAS, COSTS, DATASETS, EPSILON, LAMBDAS,  # noqa: E402
                                RESULTS, SEEDS, THETA, TIME_LIMIT, depths_for, metrics,
                                min_leafs, select)

HYBRID_BETAS = [0.003, 0.01, 0.03, 0.1]
HYBRID_ALPHA_FRACS = [0.0, 0.002, 0.01]
ABLATION_LIMIT = 120

METHODS = ["cart", "c45", "ec45", "optimal_plain", "optimal_cost", "hybrid"]
STUDIES = ["warmstart", "ablation"]


# --------------------------------------------------------------------------
def fit_and_score(make, split, config):
    """Fit one configuration; return a result row (status 'timeout' if needed)."""
    row = dict(config)
    t0 = time.perf_counter()
    try:
        model = make().fit(split.X_train, split.y_train, split.costs)
    except SolveTimeout:
        row.update(status="timeout", train_time=time.perf_counter() - t0)
        return row, None
    row.update(status="ok", train_time=time.perf_counter() - t0, **metrics(model, split))
    if hasattr(model, "objective_"):
        row["train_J_per_example"] = model.objective_ / len(split.y_train)
        row["solver_calls"] = model.stats_.get("calls", 0)
    return row, model


def grid(method, dataset, n_train):
    """Yield (config dict, model factory)."""
    if method == "cart":
        for d, ccp in itertools.product([2, 3, 4, None], [0.0, 1e-4, 1e-3, 3e-3, 1e-2]):
            yield dict(d=d, ccp_alpha=ccp), lambda d=d, ccp=ccp: CARTTree(max_depth=d, ccp_alpha=ccp)
    elif method == "c45":
        for d in [2, 3, 4, None]:
            yield dict(d=d), lambda d=d: GreedyTree(mode="impurity", criterion="entropy",
                                                    theta=THETA, max_depth=d)
    elif method == "ec45":
        for lam in LAMBDAS:
            yield dict(lam=lam), lambda lam=lam: GreedyTree(lam=lam, criterion="entropy", theta=THETA)
    elif method == "optimal_plain":
        for d in depths_for(dataset):
            yield dict(d=d), lambda d=d: OptimalTree(max_depth=d, time_limit=TIME_LIMIT)
    elif method == "optimal_cost":
        for d in depths_for(dataset):
            alphas = ALPHA_FRACS if d < 4 else [0.0]          # depth 4: keep the grid affordable
            for b, af, m in itertools.product(BETAS, alphas, min_leafs(n_train)):
                a = af * n_train
                yield (dict(d=d, beta=b, alpha_frac=af, alpha=a, m=m),
                       lambda d=d, b=b, a=a, m=m: OptimalTree(max_depth=d, alpha=a, beta=b, min_leaf=m,
                                                              time_limit=TIME_LIMIT))
    else:
        raise ValueError(method)


# --------------------------------------------------------------------------
def run_task(method, dataset, seed, costs):
    out_dir = os.path.join(RESULTS, "raw", method)
    out = os.path.join(out_dir, f"{dataset}_{costs}_s{seed}.csv")
    if os.path.exists(out):
        return out, "cached"
    os.makedirs(out_dir, exist_ok=True)
    try:
        split = load_split(dataset, seed, costs)
        n = len(split.y_train)
        rows = []
        if method in ("cart", "c45", "ec45", "optimal_plain", "optimal_cost"):
            for config, make in grid(method, dataset, n):
                row, _ = fit_and_score(make, split, config)
                rows.append(row)
        elif method == "hybrid":
            rows = run_hybrid(split, n)
        elif method == "warmstart":
            rows = run_warmstart(split, dataset, n)
        elif method == "ablation":
            rows = run_ablation(split, dataset)
        df = pd.DataFrame(rows)
        df.insert(0, "costs", costs)
        df.insert(0, "seed", seed)
        df.insert(0, "dataset", dataset)
        df.insert(0, "method", method)
        df.to_csv(out, index=False)
        return out, "done"
    except Exception:
        return out, "ERROR\n" + traceback.format_exc()


def run_hybrid(split, n):
    """EC4.5 with lambda tuned by the selection rule is the greedy reference;
    the hybrid then tunes (top_depth, beta, alpha, m) on top of that tree."""
    ec_rows, ec_models = [], {}
    for lam in LAMBDAS:
        row, model = fit_and_score(lambda lam=lam: GreedyTree(lam=lam, criterion="entropy", theta=THETA),
                                   split, dict(lam=lam))
        ec_rows.append(row)
        ec_models[lam] = model
    lam = float(select(pd.DataFrame(ec_rows))["lam"])
    greedy = ec_models[lam]
    g_train_cost = greedy.expected_cost(split.X_train)

    rows = []
    # wider beta/alpha than optimal_cost: the full greedy tree fits the training data
    # almost perfectly, so replacements only pay off once complexity is priced in
    for top, b, af, m in itertools.product([1, 2], HYBRID_BETAS, HYBRID_ALPHA_FRACS, min_leafs(n)):
        a = af * n
        config = dict(top_depth=top, beta=b, alpha_frac=af, alpha=a, m=m, lam=lam, eps=EPSILON)
        make = lambda: _HybridWithGreedy(greedy, top_depth=top, exact_depth=3, alpha=a, beta=b,
                                         min_leaf=m, epsilon=EPSILON, lam=lam, theta=THETA,
                                         time_limit=TIME_LIMIT)
        row, model = fit_and_score(make, split, config)
        if model is not None:
            rec = model.replacements_
            row.update(greedy_train_cost=g_train_cost,
                       cost_ratio_vs_greedy=row["train_cost"] / g_train_cost if g_train_cost else np.nan,
                       frontier_nodes=len(rec), replaced=sum(r["accepted"] for r in rec))
        rows.append(row)
    return rows


class _HybridWithGreedy(HybridTree):
    """HybridTree whose `fit` reuses an already fitted greedy tree."""

    def __init__(self, greedy, **kw):
        super().__init__(**kw)
        self._greedy = greedy

    def fit(self, X, y, costs=None):
        return super().fit(X, y, costs, greedy=self._greedy)


def run_warmstart(split, dataset, n):
    """Same problems solved cold and warm, back to back in the same process."""
    rows = []
    for d, b, af, m in itertools.product([d for d in depths_for(dataset) if d >= 3],
                                         [0.001, 0.01], ALPHA_FRACS, min_leafs(n)):
        a = af * n
        res = {}
        for warm in (False, True):
            model = OptimalTree(max_depth=d, alpha=a, beta=b, min_leaf=m, warm_start=warm,
                                time_limit=TIME_LIMIT)
            t0 = time.perf_counter()
            try:
                model.fit(split.X_train, split.y_train, split.costs)
                res[warm] = (time.perf_counter() - t0, model)
            except SolveTimeout:
                res[warm] = (np.nan, None)
        (tc, mc), (tw, mw) = res[False], res[True]
        rows.append(dict(d=d, beta=b, alpha_frac=af, alpha=a, m=m,
                         status="ok" if mc is not None and mw is not None else "timeout",
                         time_cold=tc, time_warm=tw,
                         time_greedy=mw.warm_start_time_ if mw is not None else np.nan,
                         calls_cold=mc.stats_["calls"] if mc is not None else np.nan,
                         calls_warm=mw.stats_["calls"] if mw is not None else np.nan,
                         J_opt=mc.objective_int_ if mc is not None else np.nan,
                         J_warm_ub=mw.warm_start_value_ if mw is not None else np.nan,
                         J_leaf=float(mc.objective_function_.leaf_value(
                             np.bincount(split.y_train))) if mc is not None else np.nan,
                         same_optimum=(mc is not None and mw is not None
                                       and mc.objective_int_ == mw.objective_int_)))
    return rows


def run_ablation(split, dataset):
    """Runtime of solver variants at depth 3 (and 4 on the small datasets)."""
    variants = {
        "full": dict(),
        "no_similarity": dict(use_similarity_lb=False),
        "no_bounds": dict(use_bounds=False, use_similarity_lb=False),
        "no_depth2": dict(use_depth2=False),
        "plain_dp": dict(use_depth2=False, use_bounds=False, use_similarity_lb=False),
    }
    small = dataset in ("tic-tac-toe", "breast-cancer-wisconsin")
    rows = []
    for d in ([3, 4] if small else [3]):
        for b in (0.0, 0.003):
            for name, kw in variants.items():
                model = OptimalTree(max_depth=d, beta=b, time_limit=ABLATION_LIMIT, **kw)
                t0 = time.perf_counter()
                try:
                    model.fit(split.X_train, split.y_train, split.costs)
                    rows.append(dict(d=d, beta=b, variant=name, status="ok",
                                     time=time.perf_counter() - t0, calls=model.stats_["calls"],
                                     J=model.objective_int_))
                except SolveTimeout:
                    rows.append(dict(d=d, beta=b, variant=name, status="timeout", time=float(ABLATION_LIMIT)))
    return rows


# --------------------------------------------------------------------------
HEAVY = {"optimal_cost": 10, "warmstart": 8, "hybrid": 5, "optimal_plain": 4, "ablation": 3}
BIG = {"bank-marketing": 3, "default-credit-card": 3, "letter": 2, "spambase": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, help="methods/studies to run")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = ap.parse_args()

    todo = args.only or METHODS + STUDIES
    tasks = []
    for method in todo:
        seeds = [0] if method in STUDIES else args.seeds
        costs = ["unit"] if method == "ablation" else COSTS
        for dataset, seed, c in itertools.product(args.datasets, seeds, costs):
            tasks.append((method, dataset, seed, c))
    tasks.sort(key=lambda t: -HEAVY.get(t[0], 1) * BIG.get(t[1], 1))   # longest first
    print(f"{len(tasks)} tasks on {args.jobs} workers", flush=True)

    t0 = time.time()
    results = Parallel(n_jobs=args.jobs, verbose=0, return_as="generator_unordered")(
        delayed(run_task)(*t) for t in tasks)
    for i, (path, status) in enumerate(results, 1):
        print(f"[{i}/{len(tasks)} {time.time() - t0:7.0f}s] {status.splitlines()[0]:6s} "
              f"{os.path.relpath(path, RESULTS)}", flush=True)
        if status.startswith("ERROR"):
            print(status, flush=True)


if __name__ == "__main__":
    main()
