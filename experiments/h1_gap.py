"""H1: RIR's (EC4.5's) measured approximation gap against the exact cost optimum.

    python experiments/h1_gap.py                  # from existing results only
    python experiments/h1_gap.py --run-capped     # also fit depth-capped EC4.5
                                                  # (needs OpenML access)

For every EC4.5 configuration (dataset x cost setting x seed x lambda), the
reference is the *cheapest exact tree with equal-or-better training accuracy*:
among all Optimal-J and Optimal (errors) fits of the same seed and cost setting
whose depth cap is <= the greedy tree's cap, the one with the lowest training
expected cost.  The gap is

    gap = expected_cost(EC4.5) / expected_cost(cheapest accuracy-matched exact tree)

computed on the training split (where ZG's guarantee lives) and, as a check,
on the test split.  It is put next to ln(n_train), the shape of ZG's O(log n)
bound (the bound's constant is not specified, so this is an order of magnitude
comparison, not a test of the theorem).

Two reasons the measured gap is a LOWER bound on the true one:
  * the exact reference is the cheapest tree in a finite (beta, alpha, m, d)
    grid, not the true constrained optimum min{cost : acc >= a};
  * the exact trees have depth <= 4 (<= 5 on breast-w, bank and default once
    experiments/depth5.py has been run), so a deeper, cheaper tree of the
    same accuracy could exist (only relevant when the greedy tree is uncapped).

Depth-5 Optimal-J fits (results/raw/optimal_cost_d5/, from experiments/depth5.py)
are added to the reference pool when present, and then the gap is also
computed with the depth<=4 pool only, side by side in
results/h1_gap_d4_vs_d5.csv.

Settings:
  cap = "none" : the EC4.5 trees of the main experiment (full depth, from
                 results/all_configs.csv).  On most datasets no depth <= 4 tree
                 reaches their training accuracy; those rows are kept with
                 feasible = False and no gap.
  cap = 2,3,4  : EC4.5 with max_depth = cap (results/raw/ec45_capped/, written
                 by --run-capped).  Optimal (errors) at depth d is the most
                 accurate depth <= d tree, so a reference always exists.

Outputs: results/h1_gap.csv (one row per EC4.5 configuration, `selected` marks
the lambda chosen by the validation rule), results/h1_gap_summary.csv and
figures/h1_gap.png.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (COSTS, FIGURES, LAMBDAS, RESULTS, SEEDS,  # noqa: E402
                                THETA, select)

# Training-split sizes from REPORT.md section 4.1 (70% of each dataset).
N_TRAIN = {"tic-tac-toe": 670, "breast-cancer-wisconsin": 489, "spambase": 3220,
           "bank-marketing": 31647, "default-credit-card": 21000, "letter": 14000}
# The smallest datasets for which capped EC4.5 runs are affordable.
CAPPED_DATASETS = ["breast-cancer-wisconsin", "bank-marketing", "default-credit-card"]
CAPS = [2, 3, 4]
EXACT_METHODS = ("optimal_cost", "optimal_plain")
KEYS = ["dataset", "costs", "seed"]
ACC_TOL = 1e-9          # accuracies are ratios of integers; this only absorbs float noise


# --------------------------------------------------------------------------
def cheapest_exact(exact: pd.DataFrame, train_acc: float, cap=None):
    """Cheapest (training expected cost) exact tree with train_acc >= `train_acc`
    and depth cap <= `cap` (any cap if None).  Ties: higher accuracy, fewer
    nodes.  Returns the row, or None if no exact tree is accurate enough."""
    ok = exact[(exact["status"] == "ok") & (exact["train_acc"] >= train_acc - ACC_TOL)]
    if cap is not None:
        ok = ok[ok["d"] <= cap]
    if ok.empty:
        return None
    ok = ok.sort_values(["train_cost", "train_acc", "n_nodes"], ascending=[True, False, True])
    return ok.iloc[0]


def _ratio(num: float, den: float) -> float:
    if den > 0:
        return num / den
    return 1.0 if num == 0 else math.inf


def gap_rows(greedy: pd.DataFrame, exact: pd.DataFrame) -> pd.DataFrame:
    """One output row per greedy configuration.  `greedy` needs columns
    dataset, costs, seed, lam, cap (NaN = uncapped), train/val/test acc and
    cost, depth, n_nodes, status; `exact` the usual raw result columns."""
    out = []
    exact_by_key = {k: g for k, g in exact.groupby(KEYS)}
    for _, r in greedy[greedy["status"] == "ok"].iterrows():
        key = (r["dataset"], r["costs"], r["seed"])
        cap = None if pd.isna(r["cap"]) else int(r["cap"])
        ex = exact_by_key.get(key)
        ref = None if ex is None else cheapest_exact(ex, r["train_acc"], cap)
        n = N_TRAIN.get(r["dataset"], np.nan)
        row = dict(dataset=r["dataset"], costs=r["costs"], seed=int(r["seed"]),
                   cap="none" if cap is None else str(cap), lam=r["lam"],
                   selected=bool(r.get("selected", False)),
                   n_train=n, ln_n=math.log(n) if n == n else np.nan,
                   greedy_depth=int(r["depth"]), greedy_nodes=int(r["n_nodes"]),
                   greedy_train_acc=r["train_acc"], greedy_train_cost=r["train_cost"],
                   greedy_test_acc=r["test_acc"], greedy_test_cost=r["test_cost"],
                   feasible=ref is not None)
        if ref is not None:
            row.update(exact_method=ref["method"], exact_d=int(ref["d"]),
                       exact_beta=ref.get("beta", np.nan), exact_m=ref.get("m", np.nan),
                       exact_depth=int(ref["depth"]), exact_nodes=int(ref["n_nodes"]),
                       exact_train_acc=ref["train_acc"], exact_train_cost=ref["train_cost"],
                       exact_test_acc=ref["test_acc"], exact_test_cost=ref["test_cost"],
                       gap_train=_ratio(r["train_cost"], ref["train_cost"]),
                       gap_test=_ratio(r["test_cost"], ref["test_cost"]))
            row["gap_over_ln_n"] = row["gap_train"] / row["ln_n"]
        out.append(row)
    return pd.DataFrame(out)


def mark_selected(greedy: pd.DataFrame) -> pd.DataFrame:
    """Flag the lambda the validation rule picks, per (dataset, costs, seed, cap)."""
    greedy = greedy.copy()
    greedy["selected"] = False
    cap_key = greedy["cap"].fillna(-1)
    for _, g in greedy.groupby(KEYS + [cap_key]):
        s = select(g)
        if s is not None:
            greedy.loc[s.name, "selected"] = True
    return greedy


def summarise(gaps: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x costs x cap: selected-lambda gap over seeds, and the
    range over all lambdas."""
    rows = []
    for (ds, c, cap), g in gaps.groupby(["dataset", "costs", "cap"]):
        sel = g[g["selected"]]
        feas = g[g["feasible"]]
        sel_f = sel[sel["feasible"]]
        rows.append(dict(
            dataset=ds, costs=c, cap=cap, ln_n=g["ln_n"].iloc[0],
            seeds_feasible=f"{len(sel_f)}/{len(sel)}",
            gap_sel_median=sel_f["gap_train"].median() if len(sel_f) else np.nan,
            gap_sel_min=sel_f["gap_train"].min() if len(sel_f) else np.nan,
            gap_sel_max=sel_f["gap_train"].max() if len(sel_f) else np.nan,
            gap_test_sel_median=sel_f["gap_test"].median() if len(sel_f) else np.nan,
            configs_feasible=f"{len(feas)}/{len(g)}",
            gap_all_median=feas["gap_train"].median() if len(feas) else np.nan,
            gap_all_max=feas["gap_train"].max() if len(feas) else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def load_depth5(results=RESULTS) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(results, "raw", "optimal_cost_d5", "*.csv")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_uncapped(results=RESULTS, max_exact_depth=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """EC4.5 rows of the main run, and the exact reference pool: the main
    run's exact fits plus any depth-5 fits, limited to d <= max_exact_depth."""
    a = pd.read_csv(os.path.join(results, "all_configs.csv"))
    greedy = a[a["method"] == "ec45"].copy()
    greedy["cap"] = np.nan
    exact = a[a["method"].isin(EXACT_METHODS)].copy()
    d5 = load_depth5(results)
    if not d5.empty:
        exact = pd.concat([exact, d5], ignore_index=True)
    if max_exact_depth is not None:
        exact = exact[exact["d"] <= max_exact_depth]
    return greedy, exact


def load_capped(results=RESULTS) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(results, "raw", "ec45_capped", "*.csv")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def run_capped(datasets=CAPPED_DATASETS, caps=CAPS, seeds=SEEDS, results=RESULTS,
               loader=None):
    """Fit EC4.5 with max_depth in `caps` over the full lambda grid; one CSV per
    (dataset, costs, seed), resumable.  `loader(name, seed, costs)` defaults
    to costtree.data.load_split (OpenML)."""
    from costtree.greedy import GreedyTree
    from experiments.common import metrics
    if loader is None:
        from costtree.data import load_split as loader
    out_dir = os.path.join(results, "raw", "ec45_capped")
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for ds in datasets:
        for costs in COSTS:
            for seed in seeds:
                out = os.path.join(out_dir, f"{ds}_{costs}_s{seed}.csv")
                if os.path.exists(out):
                    continue
                split = loader(ds, seed, costs)
                rows = []
                for cap in caps:
                    for lam in LAMBDAS:
                        m = GreedyTree(lam=lam, criterion="entropy", theta=THETA, max_depth=cap)
                        m.fit(split.X_train, split.y_train, split.costs)
                        rows.append(dict(method="ec45_capped", dataset=ds, seed=seed, costs=costs,
                                         cap=cap, lam=lam, status="ok", **metrics(m, split)))
                pd.DataFrame(rows).to_csv(out, index=False)
                written.append(out)
    return written


def compare_depths(gaps4: pd.DataFrame, gaps5: pd.DataFrame) -> pd.DataFrame:
    """Selected-lambda, uncapped EC4.5: the gap with the depth<=4 reference
    pool next to the gap with the depth<=5 pool, per dataset x costs (only
    where the two pools differ, i.e. datasets with depth-5 fits)."""
    k = KEYS + ["cap", "lam"]
    cols = ["feasible", "gap_train", "exact_d"]
    a = gaps4[gaps4["selected"] & (gaps4["cap"] == "none")].set_index(k).reindex(columns=cols)
    b = gaps5[gaps5["selected"] & (gaps5["cap"] == "none")].set_index(k).reindex(columns=cols)
    m = a.join(b, lsuffix="_d4", rsuffix="_d5").reset_index()
    rows = []
    for (ds, c), g in m.groupby(["dataset", "costs"]):
        f4, f5 = g[g["feasible_d4"] == True], g[g["feasible_d5"] == True]  # noqa: E712
        both = g[(g["feasible_d4"] == True) & (g["feasible_d5"] == True)]  # noqa: E712
        rows.append(dict(
            dataset=ds, costs=c,
            seeds_feasible_d4=f"{len(f4)}/{len(g)}", seeds_feasible_d5=f"{len(f5)}/{len(g)}",
            gap_median_d4=f4["gap_train_d4"].median() if len(f4) else np.nan,
            gap_median_d5=f5["gap_train_d5"].median() if len(f5) else np.nan,
            gap_max_d5=f5["gap_train_d5"].max() if len(f5) else np.nan,
            seeds_gap_increased=int((both["gap_train_d5"] > both["gap_train_d4"] + 1e-12).sum()),
            seeds_ref_is_d5=int((f5["exact_d_d5"] == 5).sum())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
SHORT = {"tic-tac-toe": "tic-tac-toe", "breast-cancer-wisconsin": "breast-w",
         "spambase": "spambase", "bank-marketing": "bank", "default-credit-card": "default",
         "letter": "letter"}
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
CAP_COLOR = {"none": BLUE, "2": ORANGE, "3": AQUA, "4": "#6c5ce7"}


def plot(gaps: pd.DataFrame, path: str):
    sel = gaps[gaps["selected"] & gaps["feasible"]]
    datasets = [d for d in N_TRAIN if d in set(gaps["dataset"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, costs in zip(axes, ["unit", "random"]):
        caps = [c for c in ["none", "2", "3", "4"] if c in set(gaps["cap"])]
        width = 0.8 / max(len(caps), 1)
        for i, ds in enumerate(datasets):
            ln_n = math.log(N_TRAIN[ds])
            ax.plot([i - 0.42, i + 0.42], [ln_n, ln_n], color=GREY, lw=1.5, ls="--",
                    label="ln(n_train)" if i == 0 else None)
            for j, cap in enumerate(caps):
                x = i - 0.4 + width * (j + 0.5)
                allg = gaps[(gaps["dataset"] == ds) & (gaps["costs"] == costs) & (gaps["cap"] == cap)]
                g = sel[(sel["dataset"] == ds) & (sel["costs"] == costs) & (sel["cap"] == cap)]
                n_sel = int(allg["selected"].sum())
                if n_sel:
                    ax.text(x, 0.02 + 0.045 * (j % 2), f"{len(g)}/{n_sel}", ha="center", va="bottom",
                            fontsize=6.5,
                            color=GREY, transform=ax.get_xaxis_transform())
                ax.scatter(np.full(len(g), x), g["gap_train"], s=22, color=CAP_COLOR[cap],
                           alpha=0.85, edgecolor="white", linewidth=0.5,
                           label=(f"EC4.5 cap={cap}" if cap != "none" else "EC4.5 full depth")
                           if i == 0 else None)
        ax.axhline(1.0, color="black", lw=0.8)
        ax.set_ylim(0.4, 30)
        ax.set_yscale("log")
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels([SHORT[d] for d in datasets], rotation=20)
        ax.set_title(f"{costs} costs")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("training expected cost: EC4.5 / cheapest\nexact tree with >= training accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8)
    fig.text(0.5, -0.02, "one dot per seed (validation-selected lambda); k/5 = seeds where some exact tree "
             "(depth <= 4, plus depth-5 fits where run; depth <= cap for capped EC4.5) reaches EC4.5's training "
             "accuracy (the others have no defined gap)", ha="center", fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build(results=RESULTS, max_exact_depth=None) -> pd.DataFrame:
    greedy, exact = load_uncapped(results, max_exact_depth)
    capped = load_capped(results)
    if not capped.empty:
        greedy = pd.concat([greedy, capped], ignore_index=True)
    greedy = mark_selected(greedy.reset_index(drop=True))
    return gap_rows(greedy, exact)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-capped", action="store_true",
                    help="fit depth-capped EC4.5 on the small datasets first (needs OpenML)")
    args = ap.parse_args(argv)
    if args.run_capped:
        run_capped()
    gaps = build()
    gaps.to_csv(os.path.join(RESULTS, "h1_gap.csv"), index=False)
    summary = summarise(gaps)
    summary.to_csv(os.path.join(RESULTS, "h1_gap_summary.csv"), index=False)
    plot(gaps, os.path.join(FIGURES, "h1_gap.png"))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(2).to_string(index=False))
    if not load_depth5().empty:
        cmp = compare_depths(build(max_exact_depth=4), gaps)
        cmp.to_csv(os.path.join(RESULTS, "h1_gap_d4_vs_d5.csv"), index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(cmp.round(2).to_string(index=False))
    else:
        print("no depth-5 fits (results/raw/optimal_cost_d5/): reference pool is depth <= 4")


if __name__ == "__main__":
    main()
