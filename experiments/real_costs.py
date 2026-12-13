"""Real test costs: medical datasets with published per-test prices.

    python experiments/real_costs.py               # real data (OpenML, or data_cache/)
    python experiments/real_costs.py --synthetic   # schema-matched stand-ins, no download

Data and costs.  Three UCI medical datasets for which Turney (1995, JAIR 2,
369-409, Appendix A) published the price of every test, in Canadian dollars
(Ontario Health Insurance fee schedule); the tables are in
`costtree.data.TURNEY_COSTS`:

    heart-cleveland  303 rows, 13 tests from $1 (age, sex) to $102.90 (thallium scan)
    hepatitis        155 rows, 19 tests, $1 (history/exam) to $8.30 (protime)
    pima-diabetes    768 rows,  8 tests, $1 except glucose $17.61, insulin $22.78

Costs are the standalone ("full") prices; Turney's group discounts (a second
blood test, or a second measurement from the same exercise test, is cheaper)
are not modelled, so every cost below is an upper bound on Turney's.  The
solver needs integer costs, so they are stored in cents.

Accounting.  A column is binarised into several tests (k-means bins / one-hot
levels), and a patient pays a test's price once: costs are attribute-level
(each column paid once per path, `attributes=` of the solver, derivation §7).
Optimal-J and EC4.5 optimise that cost directly.  CART ignores costs.  The
hybrid does not support attribute-level costs yet, so it is fitted with
per-test costs (it believes a second bin of the same column is paid again) and,
like every other tree, scored under the attribute-level accounting.

beta.  beta is per cent internally; the grid below is BETAS_DOLLAR / 100, so
beta = 0.001/$ means $1,000 of tests are worth one error.

Methods (5 seeds, 70/10/20 split, selection rule of experiments/common.py with
attribute-level validation cost):
  cart          d in {2,3,4,none} x ccp_alpha
  ec45          ZG's EC4.5, lambda grid, full depth (and capped at 2/3/4, for H1)
  optimal_plain exact, errors only, d in {2,3,4}
  optimal_cost  exact J, d in {2,3,4} x beta x alpha (d < 4) x m
  hybrid        EC4.5 (tuned lambda, per-test) top 1 or 2 levels + exact depth-3 subtrees

H1.  For every EC4.5 tree (uncapped and capped), the cheapest exact tree
(optimal_cost or optimal_plain, depth cap <= the greedy cap) with equal or
better training accuracy, as in experiments/h1_gap.py.

Outputs (real data):  results/real_costs.csv (every configuration),
  results/real_costs_summary.csv (selected per seed, means over seeds),
  results/real_costs_h1_gap.csv, results/real_costs_h1_summary.csv
  (synthetic): the same names with _synthetic before .csv
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from costtree import CARTTree, GreedyTree, HybridTree, OptimalTree, SolveTimeout  # noqa: E402
from costtree.data import (COST_UNIT, REAL_COST_DATASETS, Binarizer, Split,  # noqa: E402
                           real_attribute_costs)
from costtree.tree import path_costs  # noqa: E402
from experiments import h1_gap  # noqa: E402
from experiments.common import (FIGURES, ALPHA_FRACS, EPSILON, LAMBDAS, RESULTS, SEEDS, THETA,  # noqa: E402
                                select)

DATASETS = REAL_COST_DATASETS
BETAS_DOLLAR = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
HYBRID_BETAS_DOLLAR = [0.001, 0.003, 0.01, 0.03]
HYBRID_ALPHA_FRACS = [0.0, 0.002, 0.01]
DEPTHS = [2, 3, 4]
CAPS = [2, 3, 4]
TIME_LIMIT = 300
CCP = [0.0, 1e-4, 1e-3, 3e-3, 1e-2]


def per_cent(beta_dollar: float) -> float:
    return beta_dollar / COST_UNIT


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def real_split(name, seed) -> Split:
    from costtree.data import load_split
    return load_split(name, seed, "real")


# Column schemas of the OpenML versions (data ids 49, 55, 37): numeric columns
# as (mean, sd, lo, hi), nominal ones as their levels.
_SCHEMA = {
    "heart-cleveland": (303, 0.46, {
        "age": (54, 9, 29, 77), "sex": ["female", "male"],
        "cp": ["asympt", "atyp_angina", "non_anginal", "typ_angina"],
        "trestbps": (131, 17, 94, 200), "chol": (246, 52, 126, 564), "fbs": ["f", "t"],
        "restecg": ["left_vent_hyper", "normal", "st_t_wave_abnormality"],
        "thalach": (150, 23, 71, 202), "exang": ["no", "yes"], "oldpeak": (1.0, 1.2, 0, 6.2),
        "slope": ["down", "flat", "up"], "ca": [0, 1, 2, 3],
        "thal": ["fixed_defect", "normal", "reversable_defect"]},
        ["thal", "ca", "cp", "oldpeak", "age"]),
    "hepatitis": (155, 0.21, {
        "AGE": (41, 12, 7, 78), "SEX": ["female", "male"],
        **{c: ["no", "yes"] for c in ["STEROID", "ANTIVIRALS", "FATIGUE", "MALAISE", "ANOREXIA",
                                      "LIVER_BIG", "LIVER_FIRM", "SPLEEN_PALPABLE", "SPIDERS",
                                      "ASCITES", "VARICES"]},
        "BILIRUBIN": (1.4, 1.2, 0.3, 8), "ALK_PHOSPHATE": (105, 51, 26, 295),
        "SGOT": (86, 89, 14, 648), "ALBUMIN": (3.8, 0.65, 2.1, 6.4), "PROTIME": (62, 23, 0, 100),
        "HISTOLOGY": ["no", "yes"]},
        ["ALBUMIN", "ASCITES", "BILIRUBIN", "SPIDERS", "HISTOLOGY"]),
    "pima-diabetes": (768, 0.35, {
        "preg": (3.8, 3.4, 0, 17), "plas": (121, 32, 0, 199), "pres": (69, 19, 0, 122),
        "skin": (21, 16, 0, 99), "insu": (80, 115, 0, 846), "mass": (32, 8, 0, 67),
        "pedi": (0.47, 0.33, 0.08, 2.42), "age": (33, 12, 21, 81)},
        ["plas", "mass", "age", "preg", "insu"]),
}


def synthetic_frame(name, seed):
    """A DataFrame with the real dataset's columns, types and size, and a label
    driven by a few columns (mostly the informative ones of the real data,
    several of them expensive).  Numbers from it are pipeline checks only."""
    n, pos_rate, cols, signal = _SCHEMA[name]
    rng = np.random.default_rng(seed)
    data, z = {}, np.zeros(n)
    for c, spec in cols.items():
        if isinstance(spec, list):
            v = rng.integers(0, len(spec), size=n)
            data[c] = pd.Categorical([spec[i] for i in v], categories=spec) \
                if not isinstance(spec[0], (int, np.integer)) else np.asarray(spec)[v].astype(float)
            score = (v - v.mean()) / (v.std() + 1e-9)
        else:
            mu, sd, lo, hi = spec
            x = np.clip(rng.normal(mu, sd, size=n), lo, hi)
            data[c] = np.round(x, 2)
            score = (x - x.mean()) / (x.std() + 1e-9)
        if c in signal:
            z += (1.5 - 0.25 * signal.index(c)) * score
    z += rng.normal(0, 1.0, size=n)
    y = (z > np.quantile(z, 1 - pos_rate)).astype(int)
    X = pd.DataFrame(data)
    # a few missing values, as in the real data (imputed by the Binarizer)
    for c in list(cols)[-3:]:
        X.loc[rng.random(n) < 0.03, c] = np.nan
    return X, y


def split_from_frame(name, X, y, seed) -> Split:
    """load_split's 70/10/20 stratified split + binarisation, on a given frame."""
    idx = np.arange(len(y))
    i_tr, i_rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    i_val, i_te = train_test_split(i_rest, test_size=2 / 3, stratify=y[i_rest], random_state=seed)
    b = Binarizer(seed=seed).fit(X.iloc[i_tr])
    attributes, costs = real_attribute_costs(name, b.feature_names_)
    return Split(name=name, seed=seed, X_train=b.transform(X.iloc[i_tr]), y_train=y[i_tr],
                 X_val=b.transform(X.iloc[i_val]), y_val=y[i_val],
                 X_test=b.transform(X.iloc[i_te]), y_test=y[i_te],
                 feature_names=b.feature_names_, costs=costs, attributes=attributes)


def synthetic_split(name, seed) -> Split:
    X, y = synthetic_frame(name, seed)
    return split_from_frame(name, X, y, seed)


# --------------------------------------------------------------------------
# Fitting and scoring
# --------------------------------------------------------------------------
def score(model, split: Split) -> dict:
    """Accuracy and expected cost in dollars, attribute-level (what a patient
    pays; used for selection) and per-test (every binary test charged)."""
    out = {}
    for part in ("train", "val", "test"):
        X, y = getattr(split, f"X_{part}"), getattr(split, f"y_{part}")
        out[f"{part}_acc"] = float(np.mean(model.predict(X) == y))
        out[f"{part}_cost"] = float(path_costs(model.tree_, X, split.costs, split.attributes).mean()) / COST_UNIT
        out[f"{part}_cost_test"] = float(path_costs(model.tree_, X, split.costs).mean()) / COST_UNIT
    out.update(n_nodes=model.n_nodes, n_splits=model.n_splits, depth=model.depth)
    return out


def _fit(method, config, make, split, attrs):
    row = dict(method=method, **config)
    t0 = time.perf_counter()
    try:
        if attrs is None:
            model = make().fit(split.X_train, split.y_train, split.costs)
        else:
            model = make().fit(split.X_train, split.y_train, split.costs, attributes=attrs)
    except SolveTimeout:
        row.update(status="timeout", train_time=time.perf_counter() - t0)
        return row, None
    row.update(status="ok", train_time=time.perf_counter() - t0, **score(model, split))
    return row, model


def run_split(split: Split, depths=DEPTHS, betas_dollar=BETAS_DOLLAR, lambdas=LAMBDAS,
              hybrid_betas_dollar=HYBRID_BETAS_DOLLAR, caps=CAPS, time_limit=TIME_LIMIT):
    n = len(split.y_train)
    m_grid = [1, int(math.ceil(THETA * n))]
    A = split.attributes
    rows = []
    for d, ccp in itertools.product(depths + [None], CCP):
        rows.append(_fit("cart", dict(d=d, ccp_alpha=ccp),
                         lambda d=d, ccp=ccp: CARTTree(max_depth=d, ccp_alpha=ccp), split, None)[0])
    for cap in [None] + list(caps):
        for lam in lambdas:
            rows.append(_fit("ec45", dict(lam=lam, cap=cap),
                             lambda lam=lam, cap=cap: GreedyTree(lam=lam, criterion="entropy",
                                                                 theta=THETA, max_depth=cap),
                             split, A)[0])
    for d in depths:
        rows.append(_fit("optimal_plain", dict(d=d),
                         lambda d=d: OptimalTree(max_depth=d, time_limit=time_limit), split, A)[0])
    for d in depths:
        alphas = ALPHA_FRACS if d < 4 else [0.0]
        for bd, af, m in itertools.product(betas_dollar, alphas, m_grid):
            a = af * n
            rows.append(_fit("optimal_cost", dict(d=d, beta=bd, alpha_frac=af, alpha=a, m=m),
                             lambda d=d, bd=bd, a=a, m=m: OptimalTree(
                                 max_depth=d, alpha=a, beta=per_cent(bd), min_leaf=m,
                                 time_limit=time_limit), split, A)[0])
    rows += run_hybrid(split, m_grid, lambdas, hybrid_betas_dollar, time_limit)
    df = pd.DataFrame(rows)
    df.insert(0, "costs", "real")
    df.insert(0, "seed", split.seed)
    df.insert(0, "dataset", split.name)
    df["n_train"] = n
    return df


def run_hybrid(split, m_grid, lambdas, betas_dollar, time_limit):
    """Per-test costs (HybridTree has no attribute-level mode); the greedy
    reference is per-test EC4.5 with lambda chosen by the selection rule."""
    n = len(split.y_train)
    ec_rows, ec_models = [], {}
    for lam in lambdas:
        row, model = _fit("ec45_pertest", dict(lam=lam),
                          lambda lam=lam: GreedyTree(lam=lam, criterion="entropy", theta=THETA),
                          split, None)
        ec_rows.append(row)
        ec_models[lam] = model
    lam = float(select(pd.DataFrame(ec_rows))["lam"])
    greedy = ec_models[lam]
    rows = []
    for top, bd, af, m in itertools.product([1, 2], betas_dollar, HYBRID_ALPHA_FRACS, m_grid):
        a = af * n
        make = lambda top=top, bd=bd, a=a, m=m: _Hybrid(greedy, top_depth=top, exact_depth=3, alpha=a,
                                                        beta=per_cent(bd), min_leaf=m, epsilon=EPSILON,
                                                        lam=lam, theta=THETA, time_limit=time_limit)
        row, model = _fit("hybrid", dict(top_depth=top, beta=bd, alpha_frac=af, alpha=a, m=m, lam=lam),
                          make, split, None)
        if model is not None:
            row["replaced"] = sum(r["accepted"] for r in model.replacements_)
        rows.append(row)
    return ec_rows + rows


class _Hybrid(HybridTree):
    def __init__(self, greedy, **kw):
        super().__init__(**kw)
        self._greedy = greedy

    def fit(self, X, y, costs=None):
        return super().fit(X, y, costs, greedy=self._greedy)


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
MAIN = ["cart", "ec45", "optimal_plain", "optimal_cost", "hybrid"]


def summarise(df: pd.DataFrame):
    """Selected configuration per (dataset, seed, method), means over seeds.
    EC4.5 here is the uncapped tree (as in the main experiments)."""
    main = df[df["method"].isin(MAIN) & ~((df["method"] == "ec45") & df["cap"].notna())]
    sel = []
    for _, g in main.groupby(["dataset", "seed", "method"]):
        r = select(g)
        if r is not None:
            sel.append(r)
    sel = pd.DataFrame(sel)
    cols = ["test_acc", "test_cost", "test_cost_test", "depth", "n_splits", "train_time"]
    out = sel.groupby(["dataset", "method"])[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.reset_index()
    order = {m: i for i, m in enumerate(MAIN)}
    out = out.sort_values(["dataset", "method"], key=lambda s: s.map(order) if s.name == "method" else s)
    return out, sel


def h1(df: pd.DataFrame):
    greedy = df[df["method"] == "ec45"].copy()
    greedy = h1_gap.mark_selected(greedy)
    exact = df[df["method"].isin(h1_gap.EXACT_METHODS)]
    gaps = h1_gap.gap_rows(greedy, exact)
    n = df.groupby("dataset")["n_train"].first()
    gaps["n_train"] = gaps["dataset"].map(n)
    gaps["ln_n"] = np.log(gaps["n_train"])
    if "gap_train" in gaps:
        gaps["gap_over_ln_n"] = gaps["gap_train"] / gaps["ln_n"]
    return gaps, h1_gap.summarise(gaps)


def beta_path(df: pd.DataFrame) -> pd.DataFrame:
    """Optimal-J's accuracy/cost trade-off: for every beta, the validation rule
    picks among (d, alpha, m) per seed; means over seeds."""
    oc = df[df["method"] == "optimal_cost"]
    rows = []
    for (ds, beta, seed), g in oc.groupby(["dataset", "beta", "seed"]):
        r = select(g)
        if r is not None:
            rows.append(dict(dataset=ds, beta=beta, seed=seed, test_acc=r.test_acc, test_cost=r.test_cost))
    return pd.DataFrame(rows).groupby(["dataset", "beta"])[["test_acc", "test_cost"]].mean().reset_index()


def plot(df: pd.DataFrame, summary: pd.DataFrame, path: str):
    """Test accuracy vs dollars per patient, one panel per dataset: the selected
    tree of every method (mean of seeds), Optimal-J's beta path, and EC4.5 capped
    at depth 2 (its cheapest variant)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.selection import METHOD_COLOR, METHOD_LABEL, METHOD_MARKER

    path_df = beta_path(df)
    cap2 = df[(df["method"] == "ec45") & (df["cap"] == 2)]
    sel2 = [select(g) for _, g in cap2.groupby(["dataset", "seed"])]
    cap2 = pd.DataFrame([r for r in sel2 if r is not None]).groupby("dataset")[["test_acc", "test_cost"]].mean()
    datasets = list(dict.fromkeys(summary["dataset"]))
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.3))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, datasets):
        p = path_df[path_df.dataset == ds].sort_values("test_cost")
        ax.plot(p.test_cost, 100 * p.test_acc, color=METHOD_COLOR["optimal_cost"], lw=1.2, alpha=0.6,
                label="Optimal-J, one point per beta", zorder=2)
        for m in MAIN:
            r = summary[(summary.dataset == ds) & (summary.method == m)]
            if r.empty:
                continue
            ax.scatter(r.test_cost_mean, 100 * r.test_acc_mean, s=80 if m == "optimal_cost" else 45,
                       color=METHOD_COLOR[m], marker=METHOD_MARKER[m], label=METHOD_LABEL[m],
                       edgecolor="white", linewidth=0.5, zorder=3)
        if ds in cap2.index:
            ax.scatter(cap2.loc[ds, "test_cost"], 100 * cap2.loc[ds, "test_acc"], s=45,
                       color=METHOD_COLOR["ec45_cap"], marker=METHOD_MARKER["ec45_cap"],
                       label="EC4.5, depth 2", edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xlim(left=0)
        ax.set_title(ds, fontsize=9)
        ax.set_xlabel("expected test cost ($ per patient)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.text(0.5, -0.03, "Turney (1995) prices, attribute-level; selected tree per seed (rule of §4.1), mean of 5 seeds; "
             "x axis linear below $1, log above", ha="center", fontsize=8, color="#8a8a8a")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None, **grid):
    """`grid`: keyword overrides for run_split (smaller grids in tests)."""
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
            frames.append(run_split(loader(ds, seed), **grid))
            print(f"{ds} seed {seed}: {time.perf_counter() - t0:.1f} s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "data", "synthetic" if args.synthetic else "real")
    os.makedirs(args.results, exist_ok=True)
    df.to_csv(os.path.join(args.results, f"real_costs{tag}.csv"), index=False)
    summary, _ = summarise(df)
    summary.to_csv(os.path.join(args.results, f"real_costs{tag}_summary.csv"), index=False)
    gaps, h1s = h1(df)
    gaps.to_csv(os.path.join(args.results, f"real_costs{tag}_h1_gap.csv"), index=False)
    h1s.to_csv(os.path.join(args.results, f"real_costs{tag}_h1_summary.csv"), index=False)
    fig_dir = FIGURES if os.path.abspath(args.results) == os.path.abspath(RESULTS) else args.results
    plot(df, summary, os.path.join(fig_dir, f"real_costs{tag}.png"))
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string(index=False))
    print(h1s.round(3).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
