"""Numba vs pure-numpy depth-2 backend: fit times at depth 3 and 4 (REPORT 4.5).

    python experiments/speedup.py               # real data (needs data_cache/ or OpenML)
    python experiments/speedup.py --synthetic   # shape-matched synthetic stand-ins

One mid-size configuration per dataset and depth: seed 0, unit costs,
beta = 0.003, alpha = 0, m = 1.  Both backends are run back to back in one
process (numba compiled beforehand; the compile time is reported separately),
and the J value, the tree and the search statistics must be identical.

Results are merged into results/speedup.csv, keyed on (data, dataset, depth):
rows of the other data source are kept, so the real-data rows can be added
later on a machine that has the datasets.

Synthetic stand-ins (used when OpenML is unreachable): one-hot groups like ZG's
5-bin k-means binarisation, the same number of training rows and binary
features as the real training split (REPORT 4.1), and a label from a noisy
linear rule with the real positive rate.  They are NOT the real datasets: the
times show the speed-up on data of that size and sparsity, not the times of
the experiments.
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from costtree import OptimalTree                                    # noqa: E402
from costtree.data import merge_rows                                # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT = os.path.join(RESULTS, "speedup.csv")
DATASETS = ["breast-cancer-wisconsin", "bank-marketing"]
DEPTHS = [3, 4]
CONFIG = dict(alpha=0.0, beta=0.003, min_leaf=1)
KEY = ["data", "dataset", "depth"]

# training-split shape of the real data (REPORT 4.1): rows, one-hot group sizes, positive rate
SYNTHETIC = {
    "breast-cancer-wisconsin": (489, [5] * 9, 0.345),                                 # 45 features
    "bank-marketing": (31647, [5] * 7 + [12, 3, 4, 2, 2, 3, 12, 3], 0.117),            # 76 features
}


def synthetic(name, seed=0):
    n, groups, pos = SYNTHETIC[name]
    rng = np.random.default_rng(seed)
    cols, latent = [], []
    for g in groups:
        v = rng.choice(g, size=n, p=rng.dirichlet(np.full(g, 2.0)))
        cols.append(np.eye(g, dtype=np.uint8)[v])
        latent.append(v / max(g - 1, 1))
    L = np.stack(latent, axis=1)
    w = rng.normal(size=L.shape[1]) * (rng.random(L.shape[1]) < 0.4)
    s = L @ w + rng.normal(scale=0.5, size=n)
    y = (s > np.quantile(s, 1 - pos)).astype(int)
    return np.hstack(cols), y, np.ones(sum(groups), dtype=np.int64)


def real(name, seed=0):
    from costtree.data import load_split
    sp = load_split(name, seed, "unit")
    return sp.X_train, sp.y_train, sp.costs


def tree_key(node):
    if node.feature is None:
        return ("leaf", tuple(int(c) for c in node.counts))
    return (int(node.feature), tuple(int(c) for c in node.counts),
            tree_key(node.left), tree_key(node.right))


def timed_fit(X, y, costs, depth, use_numba, repeats):
    times, model = [], None
    for _ in range(repeats):
        model = OptimalTree(max_depth=depth, use_numba=use_numba, **CONFIG).fit(X, y, costs)
        times.append(model.fit_time_)
    return float(np.median(times)), model


def compile_numba():
    """Trigger (or load from cache) the numba compilation; return its time."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(40, 5)).astype(np.uint8)
    OptimalTree(max_depth=3, use_numba=True).fit(X, rng.integers(0, 2, size=40))
    return time.perf_counter() - t0


def run(source, repeats, datasets, depths):
    compile_s = compile_numba()
    rows = []
    for name in datasets:
        X, y, costs = (synthetic if source == "synthetic" else real)(name)
        Xu, _ = merge_rows(X, y, 2)
        for d in depths:
            r = repeats if not (d == 4 and name == "bank-marketing") else 1
            t_py, m_py = timed_fit(X, y, costs, d, False, r)
            t_nb, m_nb = timed_fit(X, y, costs, d, True, r)
            same_tree = tree_key(m_py.tree_) == tree_key(m_nb.tree_)
            same_J = m_py.objective_int_ == m_nb.objective_int_
            row = dict(data=source, dataset=name, depth=d, n_train=len(y), n_distinct=len(Xu),
                       n_features=X.shape[1], **CONFIG, costs="unit", seed=0,
                       J=m_nb.objective_, J_equal=same_J, tree_equal=same_tree,
                       search_nodes=m_nb.stats_.get("calls", 0),
                       time_python_s=round(t_py, 4), time_numba_s=round(t_nb, 4),
                       speedup=round(t_py / t_nb, 2), numba_compile_s=round(compile_s, 2),
                       repeats=r, machine=f"{platform.system()} {platform.machine()}, "
                                         f"{os.cpu_count()} cpus, py {platform.python_version()}")
            print(row, flush=True)
            assert same_J and same_tree, "backends disagree"
            rows.append(row)
    return pd.DataFrame(rows)


def merge(new: pd.DataFrame):
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        keys = set(map(tuple, new[KEY].astype(str).values))
        old = old[[tuple(map(str, k)) not in keys for k in old[KEY].values]]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(KEY).to_csv(OUT, index=False)
    return new


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--synthetic", action="store_true", help="shape-matched synthetic data")
    p.add_argument("--repeats", type=int, default=3, help="median of this many fits (1 for bank d=4)")
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    p.add_argument("--depths", nargs="*", type=int, default=DEPTHS)
    a = p.parse_args(argv)
    df = run("synthetic" if a.synthetic else "real", a.repeats, a.datasets, a.depths)
    print(merge(df).to_string(index=False))


if __name__ == "__main__":
    main()
