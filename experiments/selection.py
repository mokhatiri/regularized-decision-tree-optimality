"""Cost-sensitive model selection (REPORT §6 item 4), on the existing results.

    python experiments/selection.py

The main experiment selects every method with the same rule: keep configurations
within 1 point of the best validation accuracy, then take the cheapest
(`common.select`).  On the imbalanced datasets that rule picks near-majority
trees.  This script re-selects from the *already computed* candidate
configurations (results/all_configs.csv; nothing is refitted) with two
alternative rules, applied identically to every method:

  (a) "J"   minimise validation  J/N = error rate + beta * expected cost,
            for a fixed evaluation beta (the same for all methods; for
            Optimal-J and the hybrid the training beta is just another tuned
            hyperparameter, any value may be chosen).  The alpha * #splits term
            of the training objective is a regulariser and is left out.
  (b) "AUC" maximise validation ROC AUC subject to validation expected cost
            <= budget.  The budget is k tests' worth of cost: k for unit costs,
            k * 5.5 for random costs (5.5 = mean of the uniform {1..10} test
            cost).  If no configuration of a method fits the budget, its
            cheapest configuration is taken and the row is flagged.

Outputs
  results/selected_selection.csv          the chosen configuration per rule / method / seed
  results/summary_selection.csv           mean / std over seeds per rule
  results/summary_selection_<rule>.md     summary tables (both cost settings) per rule
  results/selection_comparison.md         compact cross-rule table for bank and default
  figures/selection_budget.png            AUC vs cost under the 4-test budget, bank and default

If results/raw/ec45_capped/ exists (python experiments/h1_gap.py --run-capped),
one more method, "EC4.5 + depth cap", is selected from the uncapped EC4.5 grid
plus the capped fits (max_depth 2/3/4), on the datasets that have them.  The
plain EC4.5 rows do not change.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import COSTS, DATASETS, FIGURES, RESULTS, select  # noqa: E402

METHOD_LABEL = {
    "cart": "CART", "c45": "C4.5", "ec45": "EC4.5 (ZG)", "optimal_plain": "Optimal (errors)",
    "optimal_cost": "Optimal-J (ours)", "hybrid": "Hybrid (ours)",
    "ec45_cap": "EC4.5 + depth cap",
}
METHODS = list(METHOD_LABEL)
DATA_LABEL = {"tic-tac-toe": "tic-tac-toe", "breast-cancer-wisconsin": "breast-w",
              "spambase": "spambase", "bank-marketing": "bank-marketing",
              "default-credit-card": "default-credit", "letter": "letter (A-M vs N-Z)"}

MEAN_TEST_COST = {"unit": 1.0, "random": 5.5}
J_BETAS = [0.001, 0.01]
AUC_BUDGETS = [2, 4]                 # in tests' worth of cost


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------
def load_capped(raw_dir):
    """Depth-capped EC4.5 fits (h1_gap.py --run-capped), or an empty frame."""
    if not os.path.isdir(raw_dir):
        return pd.DataFrame()
    files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(os.path.join(raw_dir, f)) for f in files], ignore_index=True)


def add_capped_ec45(allc, capped):
    """Add method "ec45_cap": EC4.5's candidates widened by a depth cap.

    Its candidates are the uncapped EC4.5 grid (lambda only, cap = inf) plus the
    capped fits (lambda x max_depth in {2, 3, 4}), for the (dataset, costs, seed)
    groups that have capped fits.  The plain "ec45" rows are left unchanged, so
    every earlier table stays as it was and the capped variant is one more row.
    """
    if capped is None or capped.empty:
        return allc
    keys = capped[["dataset", "costs", "seed"]].drop_duplicates()
    base = allc[allc["method"] == "ec45"].merge(keys, on=["dataset", "costs", "seed"])
    base = base.assign(cap=np.inf)
    cap = capped.assign(method="ec45_cap")
    wide = pd.concat([base.assign(method="ec45_cap"), cap], ignore_index=True, sort=False)
    return pd.concat([allc, wide], ignore_index=True, sort=False)


# --------------------------------------------------------------------------
# Rules.  Each takes the candidate configurations of one (method, dataset,
# costs, seed) group and returns one row (a Series) or None.
# --------------------------------------------------------------------------
def _ok(df):
    return df[df["status"] == "ok"]


def select_j(df, beta):
    """Rule (a): minimise validation error + beta * expected cost.
    Ties: lower cost, then fewer nodes."""
    ok = _ok(df)
    if ok.empty:
        return None
    ok = ok.assign(val_J=(1.0 - ok["val_acc"]) + beta * ok["val_cost"])
    ok = ok.sort_values(["val_J", "val_cost", "n_nodes"], ascending=[True, True, True], kind="mergesort")
    return ok.iloc[0]


def select_auc_budget(df, budget):
    """Rule (b): maximise validation AUC among configurations with validation
    expected cost <= budget.  Ties: lower cost, then fewer nodes.  If nothing
    fits, return the cheapest configuration with within_budget = False."""
    ok = _ok(df)
    if ok.empty:
        return None
    ok = ok.assign(val_auc_=ok["val_auc"].fillna(0.5))
    fit = ok[ok["val_cost"] <= budget + 1e-12]
    if fit.empty:
        row = ok.sort_values(["val_cost", "val_auc_", "n_nodes"], ascending=[True, False, True],
                             kind="mergesort").iloc[0].copy()
        row["within_budget"] = False
    else:
        row = fit.sort_values(["val_auc_", "val_cost", "n_nodes"], ascending=[False, True, True],
                              kind="mergesort").iloc[0].copy()
        row["within_budget"] = True
    return row.drop(labels="val_auc_")


def rules():
    """name -> (description, function(group, costs) -> row)"""
    out = {"acc": ("accuracy within 1 pt of best, then cheapest (the main rule, §4.1)",
                   lambda g, costs: select(g))}
    for b in J_BETAS:
        out[f"J_beta{b:g}"] = (f"min validation error + {b:g} × expected cost",
                               lambda g, costs, b=b: select_j(g, b))
    for k in AUC_BUDGETS:
        out[f"auc_budget{k}"] = (f"max validation AUC s.t. expected cost ≤ {k} tests "
                                 f"({k} unit / {k * MEAN_TEST_COST['random']:g} random)",
                                 lambda g, costs, k=k: select_auc_budget(g, k * MEAN_TEST_COST[costs]))
    return out


def select_all(allc, rule_map=None):
    rule_map = rule_map or rules()
    rows = []
    for (m, d, c, s), g in allc.groupby(["method", "dataset", "costs", "seed"]):
        for name, (_, fn) in rule_map.items():
            best = fn(g, c)
            if best is not None:
                best = best.copy()
                best["rule"] = name
                if "within_budget" not in best:
                    best["within_budget"] = np.nan
                rows.append(best)
    return pd.DataFrame(rows).reset_index(drop=True)


def summarize(sel):
    sel = sel.assign(within_budget=sel["within_budget"].astype(float))
    cols = ["test_acc", "test_auc", "test_cost", "n_nodes", "depth", "within_budget"]
    g = sel.groupby(["rule", "costs", "dataset", "method"])[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_seeds"))
    return out.reset_index()


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def markdown_rule(summ, rule, description):
    lines = [f"# Selected models under rule `{rule}`\n",
             f"Rule: {description}. Same rule for every method; candidates are the configurations "
             f"of the main grid (nothing refitted). Mean ± std over 5 seeds, test set. "
             f"**Bold**: best accuracy, best AUC, lowest cost.\n"]
    budget_rule = rule.startswith("auc_budget")
    for costs in COSTS:
        lines.append(f"\n## {costs} costs\n")
        for ds in DATASETS:
            sub = summ[(summ.rule == rule) & (summ.costs == costs) & (summ.dataset == ds)].set_index("method")
            if sub.empty:
                continue
            head = "| method | accuracy | ROC AUC | expected cost | #nodes | depth |"
            sep = "|---|---|---|---|---|---|"
            if budget_rule:
                head += " seeds within budget |"
                sep += "---|"
            lines += [f"\n**{DATA_LABEL[ds]}**\n", head, sep]
            best_acc, best_auc = sub["test_acc_mean"].max(), sub["test_auc_mean"].max()
            best_cost = sub["test_cost_mean"].min()
            for m in METHODS:
                if m not in sub.index:
                    continue
                r = sub.loc[m]
                acc = f"{100 * r.test_acc_mean:.1f} ± {100 * r.test_acc_std:.1f}"
                auc = f"{r.test_auc_mean:.3f}"
                cost = f"{r.test_cost_mean:.2f} ± {r.test_cost_std:.2f}"
                if np.isclose(r.test_acc_mean, best_acc):
                    acc = f"**{acc}**"
                if np.isclose(r.test_auc_mean, best_auc):
                    auc = f"**{auc}**"
                if np.isclose(r.test_cost_mean, best_cost):
                    cost = f"**{cost}**"
                line = f"| {METHOD_LABEL[m]} | {acc} | {auc} | {cost} | {r.n_nodes_mean:.1f} | {r.depth_mean:.1f} |"
                if budget_rule:
                    line += f" {int(round(r.within_budget_mean * r.n_seeds))}/{int(r.n_seeds)} |"
                lines.append(line)
    return "\n".join(lines) + "\n"


def comparison_table(summ, datasets=("bank-marketing", "default-credit-card")):
    """Accuracy / AUC / cost of every method under every rule, for a few datasets."""
    lines = ["# Selection rules compared (test set, mean of 5 seeds)\n",
             "Cell: accuracy % / AUC / expected cost.\n"]
    rule_names = list(dict.fromkeys(summ["rule"]))
    for costs in COSTS:
        for ds in datasets:
            sub = summ[(summ.costs == costs) & (summ.dataset == ds)]
            if sub.empty:
                continue
            lines += [f"\n**{DATA_LABEL[ds]}, {costs} costs**\n",
                      "| method | " + " | ".join(f"`{r}`" for r in rule_names) + " |",
                      "|---|" + "---|" * len(rule_names)]
            for m in METHODS:
                cells = []
                for r in rule_names:
                    x = sub[(sub.rule == r) & (sub.method == m)]
                    cells.append("–" if x.empty else
                                 f"{100 * x.test_acc_mean.iloc[0]:.1f} / {x.test_auc_mean.iloc[0]:.3f} / "
                                 f"{x.test_cost_mean.iloc[0]:.2f}")
                lines.append(f"| {METHOD_LABEL[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


METHOD_COLOR = {"cart": "#8a8a8a", "c45": "#b0b0b0", "ec45": "#257de0", "ec45_cap": "#6c5ce7",
                "optimal_plain": "#f4b400", "optimal_cost": "#f47230", "hybrid": "#00b894"}
METHOD_MARKER = {"cart": "s", "c45": "D", "ec45": "o", "ec45_cap": "v", "optimal_plain": "P",
                 "optimal_cost": "*", "hybrid": "^"}


def plot_budget(summ, path, rule="auc_budget4", datasets=("bank-marketing", "default-credit-card")):
    """Test AUC vs test expected cost of every method under one selection rule,
    one panel per (dataset, costs).  The dashed line is the rule's budget."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = int(rule.replace("auc_budget", "")) if rule.startswith("auc_budget") else None
    panels = [(d, c) for c in COSTS for d in datasets]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.2))
    axes = np.atleast_1d(axes)
    for ax, (ds, costs) in zip(axes, panels):
        sub = summ[(summ.rule == rule) & (summ.costs == costs) & (summ.dataset == ds)]
        for m in METHODS:
            r = sub[sub.method == m]
            if r.empty:
                continue
            ax.scatter(r.test_cost_mean, r.test_auc_mean, s=70 if m == "optimal_cost" else 40,
                       color=METHOD_COLOR[m], marker=METHOD_MARKER[m], label=METHOD_LABEL[m],
                       edgecolor="white", linewidth=0.5, zorder=3)
        if k is not None:
            ax.axvline(k * MEAN_TEST_COST[costs], color="black", ls="--", lw=0.8)
        ax.set_title(f"{DATA_LABEL[ds]}, {costs} costs", fontsize=9)
        ax.set_xlabel("expected test cost")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test ROC AUC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8)
    fig.text(0.5, -0.03, f"rule `{rule}`, mean of 5 seeds; dashed line = budget (rows right of it are over budget)",
             ha="center", fontsize=8, color="#8a8a8a")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    allc = pd.read_csv(os.path.join(RESULTS, "all_configs.csv"))
    allc = add_capped_ec45(allc, load_capped(os.path.join(RESULTS, "raw", "ec45_capped")))
    rule_map = rules()
    sel = select_all(allc, rule_map)
    sel.to_csv(os.path.join(RESULTS, "selected_selection.csv"), index=False)
    summ = summarize(sel)
    summ.to_csv(os.path.join(RESULTS, "summary_selection.csv"), index=False)
    for name, (desc, _) in rule_map.items():
        with open(os.path.join(RESULTS, f"summary_selection_{name}.md"), "w", encoding="utf-8") as f:
            f.write(markdown_rule(summ, name, desc))
    with open(os.path.join(RESULTS, "selection_comparison.md"), "w", encoding="utf-8") as f:
        f.write(comparison_table(summ))
    plot_budget(summ, os.path.join(FIGURES, "selection_budget.png"))
    pd.set_option("display.width", 220)
    print(summ.pivot_table(index=["costs", "dataset", "method"], columns="rule",
                           values=["test_auc_mean", "test_cost_mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
