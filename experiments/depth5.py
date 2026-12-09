"""Optimal-J at depth 5 on breast-w, bank-marketing and default-credit.

    python experiments/depth5.py                    # real data (needs data_cache/ or OpenML)
    python experiments/depth5.py --summarise-only   # rebuild results/depth5*.csv from raw files
    python experiments/depth5.py --calibrate        # timings on synthetic stand-ins only

Question: does one more level of exact search close Optimal-J's accuracy gap
to the greedy trees, and how does it change RIR's measured gap (H1)?

Grid (alpha = 0 throughout, like depth 4 in the main grid):
  breast-w            beta in BETAS (6 values) x m in {1, ceil(0.005 N)}   12 fits
  bank, default       beta = 0.003, then beta = 0.0003, m = 1               2 fits
The big datasets get two points only: a depth-5 fit there takes minutes even
with the Numba depth-2 solver (see --calibrate and results/depth5_calibration.csv).
beta = 0.003 is a mid-cost point that prunes well, so it runs first and should
finish; beta = 0.0003, the most accurate point of the main grid (what H1 and
the accuracy question need), gets the rest of the task budget.

Defaults (900 s per fit, 900 s per task, 4 workers) keep the worst case near
20 x 900 / 4 s = 75 min for bank + default, plus a few minutes for breast-w.
On the synthetic stand-ins the beta = 0.003 fit takes 219 s (bank) and 838 s
(default), so beta = 0.0003 will mostly be "skipped" on default.
Memory: up to about 2 GB per worker (hashed cache keys); use --jobs 3 if short.

Every fit has a time limit (--time-limit, default 900 s).  A fit that hits it
is recorded with status "timeout"; nothing about it is reported as optimal.
Each (dataset, costs, seed) task also has a budget (--task-budget): once it is
spent, the remaining fits are recorded as "skipped".  Tasks run longest first
on --jobs workers and are resumable (one CSV per task, like run_experiments).

Outputs
  results/raw/optimal_cost_d5/<dataset>_<costs>_s<seed>.csv   one row per fit
  results/depth5.csv          all depth-5 rows (same columns as all_configs.csv)
  results/depth5_summary.csv  per dataset x costs: Optimal-J selected with the
                              main rule from the d<=4 grid vs the d<=5 grid,
                              EC4.5 for reference, best training accuracy,
                              timeouts
  results/depth5_calibration.csv  (--calibrate) times on synthetic stand-ins
"""
from __future__ import annotations

import argparse
import glob
import itertools
import math
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from costtree import OptimalTree, SolveTimeout  # noqa: E402
from experiments.common import BETAS, COSTS, RESULTS, SEEDS, THETA, metrics, select  # noqa: E402

DEPTH = 5
DATASETS = ["breast-cancer-wisconsin", "bank-marketing", "default-credit-card"]
SMALL = {"breast-cancer-wisconsin"}
BIG_BETAS = [0.003, 0.0003]
TIME_LIMIT = 900
TASK_BUDGET = 900
RAW = "optimal_cost_d5"


def grid(dataset, n_train):
    """Yield config dicts, in the order they are fitted."""
    if dataset in SMALL:
        pts = itertools.product(BETAS, [1, int(math.ceil(THETA * n_train))])
    else:
        pts = itertools.product(BIG_BETAS, [1])
    for b, m in pts:
        yield dict(d=DEPTH, beta=b, alpha_frac=0.0, alpha=0.0, m=m)


def fit_one(split, config, time_limit):
    row = dict(config)
    t0 = time.perf_counter()
    try:
        model = OptimalTree(max_depth=config["d"], alpha=config["alpha"], beta=config["beta"],
                            min_leaf=config["m"], time_limit=time_limit).fit(
            split.X_train, split.y_train, split.costs)
    except SolveTimeout:
        row.update(status="timeout", train_time=time.perf_counter() - t0)
        return row
    row.update(status="ok", train_time=time.perf_counter() - t0, **metrics(model, split))
    row["train_J_per_example"] = model.objective_ / len(split.y_train)
    row["solver_calls"] = model.stats_.get("calls", 0)
    return row


def run_task(dataset, seed, costs, results=RESULTS, time_limit=TIME_LIMIT,
             task_budget=TASK_BUDGET, loader=None):
    """Fit the depth-5 grid for one (dataset, seed, costs); resumable."""
    out_dir = os.path.join(results, "raw", RAW)
    out = os.path.join(out_dir, f"{dataset}_{costs}_s{seed}.csv")
    if os.path.exists(out):
        return out, "cached"
    if loader is None:
        from costtree.data import load_split as loader
    os.makedirs(out_dir, exist_ok=True)
    split = loader(dataset, seed, costs)
    t0 = time.perf_counter()
    rows = []
    for config in grid(dataset, len(split.y_train)):
        left = task_budget - (time.perf_counter() - t0)
        if left <= 0:
            rows.append(dict(config, status="skipped", train_time=np.nan))
            continue
        rows.append(fit_one(split, config, min(time_limit, left)))
    df = pd.DataFrame(rows)
    for col, val in (("costs", costs), ("seed", seed), ("dataset", dataset), ("method", "optimal_cost")):
        df.insert(0, col, val)
    df.to_csv(out, index=False)
    return out, "done"


def load_depth5(results=RESULTS) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(results, "raw", RAW, "*.csv")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarise(all_configs: pd.DataFrame, d5: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x costs (mean over the seeds that have depth-5 rows):
    Optimal-J chosen by the main selection rule from the depth<=4 grid and
    from the same grid plus the depth-5 fits; EC4.5's selected tree; the best
    training accuracy reachable at depth<=4 and depth<=5; fit status counts."""
    rows = []
    for (ds, c), g5 in d5.groupby(["dataset", "costs"]):
        per_seed = []
        for seed, s5 in g5.groupby("seed"):
            base = all_configs[(all_configs["dataset"] == ds) & (all_configs["costs"] == c)
                               & (all_configs["seed"] == seed)]
            oj4 = base[base["method"] == "optimal_cost"]
            oj5 = pd.concat([oj4, s5], ignore_index=True)
            s4, s45, ec = select(oj4), select(oj5), select(base[base["method"] == "ec45"])
            ok4, ok5 = oj4[oj4["status"] == "ok"], s5[s5["status"] == "ok"]
            per_seed.append(dict(
                acc4=s4["test_acc"] if s4 is not None else np.nan,
                cost4=s4["test_cost"] if s4 is not None else np.nan,
                acc5=s45["test_acc"] if s45 is not None else np.nan,
                cost5=s45["test_cost"] if s45 is not None else np.nan,
                picked_d5=bool(s45 is not None and s45["d"] == DEPTH),
                ec_acc=ec["test_acc"] if ec is not None else np.nan,
                ec_cost=ec["test_cost"] if ec is not None else np.nan,
                ec_train_acc=ec["train_acc"] if ec is not None else np.nan,
                best_train4=ok4["train_acc"].max() if len(ok4) else np.nan,
                best_train5=ok5["train_acc"].max() if len(ok5) else np.nan,
                best_test5=ok5["test_acc"].max() if len(ok5) else np.nan))
        p = pd.DataFrame(per_seed)
        st = g5["status"].value_counts()
        ok = g5[g5["status"] == "ok"]
        rows.append(dict(
            dataset=ds, costs=c, seeds=len(p),
            fits_ok=int(st.get("ok", 0)), fits_timeout=int(st.get("timeout", 0)),
            fits_skipped=int(st.get("skipped", 0)),
            d5_time_median_s=ok["train_time"].median() if len(ok) else np.nan,
            d5_time_max_s=ok["train_time"].max() if len(ok) else np.nan,
            optJ_d4_test_acc=p["acc4"].mean(), optJ_d4_test_cost=p["cost4"].mean(),
            optJ_d5_test_acc=p["acc5"].mean(), optJ_d5_test_cost=p["cost5"].mean(),
            seeds_picking_d5=int(p["picked_d5"].sum()),
            ec45_test_acc=p["ec_acc"].mean(), ec45_test_cost=p["ec_cost"].mean(),
            best_d5_test_acc=p["best_test5"].mean(),
            best_train_acc_d4=p["best_train4"].mean(), best_train_acc_d5=p["best_train5"].mean(),
            ec45_train_acc=p["ec_train_acc"].mean()))
    return pd.DataFrame(rows)


def write_outputs(results=RESULTS):
    d5 = load_depth5(results)
    if d5.empty:
        print("no depth-5 results yet")
        return None
    d5.to_csv(os.path.join(results, "depth5.csv"), index=False)
    summary = summarise(pd.read_csv(os.path.join(results, "all_configs.csv")), d5)
    summary.to_csv(os.path.join(results, "depth5_summary.csv"), index=False)
    return summary


# --------------------------------------------------------------------------
def _peak_rss_gb():
    """Peak resident memory of this process so far (Linux/macOS; NaN elsewhere)."""
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 2**20 if platform.system() == "Linux" else kb / 2**30
    except ImportError:
        return float("nan")


def calibrate(time_limit, results=RESULTS):
    """Depth 4 vs 5 times on the shape-matched synthetic stand-ins of
    experiments/speedup.py (unit costs, seed 0, alpha = 0).  NOT real data."""
    from experiments.speedup import SYNTHETIC, compile_numba, synthetic
    SYNTHETIC.setdefault("default-credit-card", (21000, [5] * 19 + [7, 4, 4], 0.221))   # 110 features
    compile_numba()
    rows = []
    for ds in DATASETS:
        X, y, costs = synthetic(ds)
        configs = [(0.003, 1)] + ([(0.003, int(math.ceil(THETA * len(y))))] if ds in SMALL else [])
        for (b, m), d in itertools.product(configs, (4, 5)):
            t0 = time.perf_counter()
            try:
                model = OptimalTree(max_depth=d, beta=b, min_leaf=m, time_limit=time_limit).fit(X, y, costs)
                status, calls, splits = "ok", model.stats_.get("calls", 0), model.n_splits
            except SolveTimeout:
                status, calls, splits = "timeout", np.nan, np.nan
            row = dict(data="synthetic", dataset=ds, depth=d, beta=b, m=m, n_train=len(y),
                       n_features=X.shape[1], status=status, time_s=round(time.perf_counter() - t0, 2),
                       time_limit_s=time_limit, search_nodes=calls, n_splits=splits,
                       process_peak_rss_gb=round(_peak_rss_gb(), 2),
                       machine=f"{platform.system()} {platform.machine()}, {os.cpu_count()} cpus, "
                               f"py {platform.python_version()}")
            print(row, flush=True)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results, "depth5_calibration.csv"), index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT, help="seconds per fit")
    ap.add_argument("--task-budget", type=float, default=TASK_BUDGET,
                    help="seconds per (dataset, costs, seed); the rest of its grid is skipped")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--calibrate", action="store_true", help="synthetic stand-ins, timings only")
    a = ap.parse_args(argv)
    if a.calibrate:
        calibrate(a.time_limit)
        return
    if not a.summarise_only:
        from joblib import Parallel, delayed
        tasks = sorted(itertools.product(a.datasets, a.seeds, COSTS),
                       key=lambda t: t[0] in SMALL)            # big datasets first
        print(f"{len(tasks)} tasks on {a.jobs} workers, {a.time_limit:.0f} s per fit, "
              f"{a.task_budget:.0f} s per task", flush=True)
        t0 = time.time()
        res = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
            delayed(run_task)(ds, s, c, RESULTS, a.time_limit, a.task_budget) for ds, s, c in tasks)
        for i, (path, status) in enumerate(res, 1):
            print(f"[{i}/{len(tasks)} {time.time() - t0:6.0f}s] {status:6s} {os.path.relpath(path, RESULTS)}",
                  flush=True)
    summary = write_outputs()
    if summary is not None:
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
