"""Attribute-level vs per-test costs, Optimal-J and EC4.5 at depth 3.

    python experiments/attr_costs.py               # real data (needs data_cache/ or OpenML)
    python experiments/attr_costs.py --synthetic   # shape-matched stand-ins, no download

Cost model.  Every original attribute (column) gets one random integer cost in
{1..10} (seed 1000 + split seed), copied to all of its one-hot / k-means bins.
The *true* cost of a tree is then the attribute-level cost: an example pays each
attribute on its path once (REPORT §2.1 caveat, derivation §7).

For every (dataset, seed, beta, m) two exact trees are fitted on the same data
and the same cost vector:
  * per_test : Optimal-J that charges every binary test (the solver as used in
               the main experiments: it believes a second bin costs again);
  * per_attr : Optimal-J with attribute-level costs (paid set in the cache key).
EC4.5 (lambda grid, depth <= 3) is fitted both ways too.  Every tree is scored
under both accountings (`*_cost_attr`, `*_cost_test`).  Selection uses the
main rule (`common.select`: best validation accuracy - 1%, then lowest
validation cost), with the attribute-level validation cost for every method.

Outputs (real data):  results/attr_costs.csv, results/attr_costs_summary.csv,
                      results/attr_costs_paired.csv (same beta, m: both exact trees)
        (synthetic):  the same names with _synthetic before .csv
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from costtree import GreedyTree, Objective, OptimalTree           # noqa: E402
from costtree.data import attribute_index, make_attribute_costs    # noqa: E402
from costtree.tree import path_costs                               # noqa: E402
from experiments.common import BETAS, RESULTS, SEEDS, THETA, select  # noqa: E402

DATASETS = ["breast-cancer-wisconsin", "bank-marketing"]
DEPTH = 3
LAMBDAS = [100.0, 10.0, 1.0, 0.0]


@dataclass
class AttrSplit:
    name: str
    seed: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    attributes: np.ndarray
    costs: np.ndarray


def real_split(name, seed) -> AttrSplit:
    from costtree.data import load_split
    s = load_split(name, seed, "unit")
    attributes = attribute_index(s.feature_names)
    costs = make_attribute_costs(attributes, "random", seed=1000 + seed)
    return AttrSplit(name, seed, s.X_train, s.y_train, s.X_val, s.y_val, s.X_test, s.y_test,
                     attributes, costs)


def synthetic_split(name, seed) -> AttrSplit:
    """Stand-in with the real attribute structure (experiments/speedup.py),
    its rows split 70/10/20 (so training is 70% of the real training size)."""
    from experiments.speedup import SYNTHETIC, synthetic
    X, y, _ = synthetic(name, seed)
    groups = SYNTHETIC[name][1]
    attributes = np.repeat(np.arange(len(groups)), groups)
    perm = np.random.default_rng(seed).permutation(len(y))
    a, b = int(0.7 * len(y)), int(0.8 * len(y))
    tr, va, te = perm[:a], perm[a:b], perm[b:]
    costs = make_attribute_costs(attributes, "random", seed=1000 + seed)
    return AttrSplit(name, seed, X[tr], y[tr], X[va], y[va], X[te], y[te], attributes, costs)


def score(model, split: AttrSplit) -> dict:
    out = {}
    for part in ("train", "val", "test"):
        X, y = getattr(split, f"X_{part}"), getattr(split, f"y_{part}")
        out[f"{part}_acc"] = float(np.mean(model.predict(X) == y))
        out[f"{part}_cost_attr"] = float(path_costs(model.tree_, X, split.costs, split.attributes).mean())
        out[f"{part}_cost_test"] = float(path_costs(model.tree_, X, split.costs).mean())
        out[f"{part}_cost"] = out[f"{part}_cost_attr"]           # what selection uses
    out.update(n_splits=model.n_splits, n_nodes=model.n_nodes, depth=model.depth)
    return out


def run_split(split: AttrSplit, depth=DEPTH, betas=BETAS) -> pd.DataFrame:
    rows = []
    m_grid = [1, int(math.ceil(THETA * len(split.y_train)))]
    for beta, m in itertools.product(betas, m_grid):
        for method, attrs in (("optimal_per_test", None), ("optimal_per_attr", split.attributes)):
            t0 = time.perf_counter()
            model = OptimalTree(max_depth=depth, beta=beta, min_leaf=m).fit(
                split.X_train, split.y_train, split.costs, attributes=attrs)
            t = time.perf_counter() - t0
            # J under the true (attribute-level) accounting, per training example
            obj = Objective(0.0, beta, m, split.costs, split.attributes)
            y_enc = np.searchsorted(model.classes_, split.y_train)
            J_attr = obj.to_float(obj.evaluate(model.tree_, split.X_train, y_enc)) / len(y_enc)
            rows.append(dict(method=method, beta=beta, m=m, lam=np.nan, status="ok",
                             train_time=t, train_J_attr=J_attr,
                             solver_calls=model.stats_.get("calls", 0), **score(model, split)))
    for lam in LAMBDAS:
        for method, attrs in (("ec45_per_test", None), ("ec45_per_attr", split.attributes)):
            t0 = time.perf_counter()
            model = GreedyTree(lam=lam, theta=THETA, max_depth=depth).fit(
                split.X_train, split.y_train, split.costs, attributes=attrs)
            rows.append(dict(method=method, beta=np.nan, m=np.nan, lam=lam, status="ok",
                             train_time=time.perf_counter() - t0, solver_calls=0,
                             **score(model, split)))
    df = pd.DataFrame(rows)
    df.insert(0, "seed", split.seed)
    df.insert(0, "dataset", split.name)
    df.insert(2, "n_attributes", int(split.attributes.max()) + 1)
    df.insert(3, "n_tests", len(split.attributes))
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Selected configuration per (dataset, seed, method), then means over seeds."""
    sel = []
    for (ds, seed, method), g in df.groupby(["dataset", "seed", "method"]):
        r = select(g)
        if r is not None:
            sel.append(r)
    sel = pd.DataFrame(sel)
    cols = ["test_acc", "test_cost_attr", "test_cost_test", "train_time"]
    out = sel.groupby(["dataset", "method"])[cols].mean().reset_index()
    out["overstatement"] = out["test_cost_test"] / out["test_cost_attr"]
    return out, sel


def paired(df: pd.DataFrame) -> pd.DataFrame:
    """Same (dataset, seed, beta, m): attribute-level cost of the per-test
    optimum vs the attribute optimum, and their accuracies."""
    key = ["dataset", "seed", "beta", "m"]
    a = df[df.method == "optimal_per_test"].set_index(key)
    b = df[df.method == "optimal_per_attr"].set_index(key)
    out = pd.DataFrame({
        "train_acc_test": a["train_acc"], "train_acc_attr": b["train_acc"],
        "train_cost_attr_of_test_tree": a["train_cost_attr"],
        "train_cost_attr_of_attr_tree": b["train_cost_attr"],
        "J_attr_of_test_tree": a["train_J_attr"], "J_attr_of_attr_tree": b["train_J_attr"],
        "time_test": a["train_time"], "time_attr": b["train_time"]}).reset_index()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--results", default=RESULTS)
    args = ap.parse_args(argv)
    loader = synthetic_split if args.synthetic else real_split
    tag = "_synthetic" if args.synthetic else ""
    frames = []
    for ds in args.datasets:
        for seed in args.seeds:
            t0 = time.perf_counter()
            frames.append(run_split(loader(ds, seed)))
            print(f"{ds} seed {seed}: {time.perf_counter() - t0:.1f} s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "data", "synthetic" if args.synthetic else "real")
    os.makedirs(args.results, exist_ok=True)
    df.to_csv(os.path.join(args.results, f"attr_costs{tag}.csv"), index=False)
    summary, _ = summarise(df)
    summary.to_csv(os.path.join(args.results, f"attr_costs{tag}_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    p = paired(df)
    assert (p["J_attr_of_attr_tree"] <= p["J_attr_of_test_tree"] + 1e-9).all()
    p["J_gain"] = 1 - p["J_attr_of_attr_tree"] / p["J_attr_of_test_tree"]
    p["differs"] = p["J_gain"] > 1e-12
    p.to_csv(os.path.join(args.results, f"attr_costs{tag}_paired.csv"), index=False)
    print(p.groupby("dataset")[["train_acc_test", "train_acc_attr", "train_cost_attr_of_test_tree",
                                "train_cost_attr_of_attr_tree", "J_gain", "differs",
                                "time_test", "time_attr"]].mean().round(4).to_string())
    return df


if __name__ == "__main__":
    main()
