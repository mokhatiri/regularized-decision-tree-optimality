"""Phase 2 analysis: model selection, summary tables, figures.

    python experiments/analyze.py

Reads results/raw/**.csv (written by run_experiments.py) and produces
  results/all_configs.csv     every configuration of every method
  results/selected.csv        the configuration chosen on validation, per seed
  results/summary.csv         mean / std over seeds of the selected models
  results/summary_<costs>.md  the same as markdown tables
  results/pareto.csv          accuracy vs expected cost as beta varies
  results/warmstart.csv, results/ablation.csv, results/hybrid_stats.csv
  figures/pareto_<costs>.png, figures/runtime.png, figures/summary_<costs>.png
"""
from __future__ import annotations

import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import COSTS, DATASETS, EPSILON, FIGURES, RESULTS, select  # noqa: E402

METHOD_LABEL = {
    "cart": "CART", "c45": "C4.5", "ec45": "EC4.5 (ZG)", "optimal_plain": "Optimal (errors)",
    "optimal_cost": "Optimal-J (ours)", "hybrid": "Hybrid (ours)",
}
METHODS = list(METHOD_LABEL)
DATA_LABEL = {"tic-tac-toe": "tic-tac-toe", "breast-cancer-wisconsin": "breast-w",
              "spambase": "spambase", "bank-marketing": "bank-marketing",
              "default-credit-card": "default-credit", "letter": "letter (A-M vs N-Z)"}

# validated palette (dataviz reference instance, light mode; 3 series max in scatters)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BASE_GRAY = "#191919", "#666666", "#e6e6e6", "#5a5a5a"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
})


def load(kind):
    files = glob.glob(os.path.join(RESULTS, "raw", kind, "*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# --------------------------------------------------------------------------
# Selection and summary
# --------------------------------------------------------------------------
def selected_models(allc):
    rows = []
    for (m, d, c, s), g in allc.groupby(["method", "dataset", "costs", "seed"]):
        best = select(g)
        if best is not None:
            rows.append(best)
    return pd.DataFrame(rows).reset_index(drop=True)


def summarize(sel):
    cols = ["test_acc", "test_auc", "test_cost", "n_nodes", "depth", "train_time"]
    g = sel.groupby(["costs", "dataset", "method"])[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_seeds"))
    return out.reset_index()


def markdown_tables(summ):
    for costs in COSTS:
        lines = [f"### {costs} costs (mean ± std over 5 seeds; test set)\n"]
        for ds in DATASETS:
            sub = summ[(summ.costs == costs) & (summ.dataset == ds)].set_index("method")
            if sub.empty:
                continue
            lines += [f"\n**{DATA_LABEL[ds]}**\n",
                      "| method | accuracy | ROC AUC | expected cost | #nodes | depth | train time (s) |",
                      "|---|---|---|---|---|---|---|"]
            best_acc = sub["test_acc_mean"].max()
            best_cost = sub["test_cost_mean"].min()
            for m in METHODS:
                if m not in sub.index:
                    continue
                r = sub.loc[m]
                acc = f"{100 * r.test_acc_mean:.1f} ± {100 * r.test_acc_std:.1f}"
                cost = f"{r.test_cost_mean:.2f} ± {r.test_cost_std:.2f}"
                if np.isclose(r.test_acc_mean, best_acc):
                    acc = f"**{acc}**"
                if np.isclose(r.test_cost_mean, best_cost):
                    cost = f"**{cost}**"
                lines.append(f"| {METHOD_LABEL[m]} | {acc} | {r.test_auc_mean:.3f} | {cost} | "
                             f"{r.n_nodes_mean:.1f} | {r.depth_mean:.1f} | {r.train_time_mean:.2f} |")
        with open(os.path.join(RESULTS, f"summary_{costs}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def head_to_head(sel):
    """Per dataset/costs: paired (over seeds) differences of ours vs. references."""
    rows = []
    key = ["dataset", "costs", "seed"]
    for ours in ("optimal_cost", "hybrid"):
        for ref in ("ec45", "optimal_plain", "cart", "c45"):
            a = sel[sel.method == ours].set_index(key)
            b = sel[sel.method == ref].set_index(key)
            j = a[["test_acc", "test_cost"]].join(b[["test_acc", "test_cost"]], rsuffix="_ref", how="inner")
            for (ds, c), g in j.groupby(level=["dataset", "costs"]):
                d_acc = 100 * (g.test_acc - g.test_acc_ref)
                d_cost = g.test_cost - g.test_cost_ref
                rows.append(dict(ours=ours, ref=ref, dataset=ds, costs=c,
                                 d_acc_mean=d_acc.mean(), d_acc_std=d_acc.std(),
                                 d_cost_mean=d_cost.mean(), d_cost_std=d_cost.std(),
                                 cost_ratio=(g.test_cost / g.test_cost_ref.replace(0, np.nan)).mean(),
                                 seeds_cheaper=int((d_cost < -1e-9).sum()),
                                 seeds_more_accurate=int((d_acc > 1e-9).sum()), n=len(g)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def pareto_data(allc):
    """Mean test accuracy / expected cost of ours as beta varies (alpha = 0, m = 1),
    beta = 0 being the errors-only optimal tree of the same depth."""
    oc = allc[(allc.method == "optimal_cost") & (allc.alpha_frac == 0) & (allc.m == 1)
              & (allc.status == "ok")]
    pl = allc[(allc.method == "optimal_plain") & (allc.status == "ok")].assign(beta=0.0)
    hy = allc[(allc.method == "hybrid") & (allc.alpha_frac == 0) & (allc.m == 1)
              & (allc.top_depth == 1) & (allc.status == "ok")].assign(d=-1)
    df = pd.concat([oc, pl, hy])
    df["family"] = np.where(df.method == "hybrid", "hybrid", "optimal")
    return (df.groupby(["costs", "dataset", "family", "d", "beta"])[["test_acc", "test_cost"]]
              .mean().reset_index())


def plot_pareto(par, summ, costs):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    markers = {"cart": "s", "c45": "^", "ec45": "D", "optimal_plain": None}
    for ax, ds in zip(axes.ravel(), DATASETS):
        sub = par[(par.costs == costs) & (par.dataset == ds)]
        for d, color in ((3, BLUE), (4, ORANGE)):
            line = sub[(sub.family == "optimal") & (sub.d == d)].sort_values("beta")
            if line.empty:
                continue
            ax.plot(line.test_cost, 100 * line.test_acc, "-o", color=color, lw=1.5, ms=4.5,
                    mec="white", mew=0.8, label=f"Optimal-J, d={d} (β sweep)", zorder=3)
            for pt, txt in ((line.iloc[0], "β=0"), (line.iloc[-1], f"β={line.iloc[-1].beta:g}")):
                ax.annotate(txt, (pt.test_cost, 100 * pt.test_acc), xytext=(3, 3),
                            textcoords="offset points", fontsize=7, color=INK2)
        hy = sub[sub.family == "hybrid"].sort_values("beta")
        if not hy.empty:
            ax.plot(hy.test_cost, 100 * hy.test_acc, "-o", color=AQUA, lw=1.5, ms=4.5,
                    mec="white", mew=0.8, label="Hybrid, top=1 (β sweep)", zorder=3)
        s = summ[(summ.costs == costs) & (summ.dataset == ds)].set_index("method")
        # CART labelled to the left, the two C4.5 variants to the right (avoids collisions)
        label_pos = {"cart": ((-5, 3), "right"), "c45": ((5, -9), "left"), "ec45": ((0, -13), "center")}
        for m, mk in markers.items():
            if m not in s.index or mk is None:
                continue
            x, y = s.loc[m, "test_cost_mean"], 100 * s.loc[m, "test_acc_mean"]
            ax.scatter([x], [y], marker=mk, s=34, color=BASE_GRAY, edgecolor="white",
                       linewidth=0.8, zorder=4)
            off, ha = label_pos[m]
            ax.annotate(METHOD_LABEL[m].replace(" (ZG)", ""), (x, y), xytext=off, ha=ha,
                        textcoords="offset points", fontsize=7, color=INK2)
        ax.margins(x=0.12, y=0.08)
        ax.set_title(DATA_LABEL[ds], loc="left")
        ax.set_xlabel("expected test cost (test set)")
        ax.set_ylabel("test accuracy (%)")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    for ax in axes.ravel()[1:]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(f"Accuracy vs expected cost as β varies ({costs} costs; mean of 5 seeds; "
                 f"gray = baselines after validation selection)", y=1.07, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"pareto_{costs}.png"))
    plt.close(fig)


def plot_runtime(ws, ab):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    ok = ws[ws.status == "ok"]
    for d, color in ((3, BLUE), (4, ORANGE)):
        s = ok[ok.d == d]
        a1.scatter(s.time_cold, s.time_warm, s=16, color=color, edgecolor="white", linewidth=0.5,
                   label=f"depth {d}", zorder=3)
    lim = [max(1e-3, ok[["time_cold", "time_warm"]].min().min() * 0.7),
           ok[["time_cold", "time_warm"]].max().max() * 1.4]
    a1.plot(lim, lim, color=INK2, lw=0.8, ls="--", zorder=2)
    a1.annotate("equal time", (lim[1] / 3, lim[1] / 3), xytext=(-55, 6), textcoords="offset points",
                fontsize=7, color=INK2)
    a1.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="time without warm start (s)",
           ylabel="time with warm start (s)")
    a1.set_title("(a) total fit time, cold vs warm", loc="left")
    a1.legend(loc="upper left")

    ratio = ok.assign(r=ok.calls_warm / ok.calls_cold)
    order = [d for d in DATASETS if d in set(ratio.dataset)]
    for i, ds in enumerate(order):
        r = ratio[ratio.dataset == ds].r
        a2.scatter(r, np.full(len(r), i) + np.linspace(-0.15, 0.15, len(r)), s=12, color=BLUE,
                   edgecolor="white", linewidth=0.4, zorder=3)
    a2.axvline(1.0, color=INK2, lw=0.8, ls="--")
    a2.set_yticks(range(len(order)), [DATA_LABEL[d] for d in order])
    a2.set_xlabel("search nodes warm / cold  (1 = no pruning gain)")
    a2.set_title("(b) search effort with warm start", loc="left")

    ab3 = ab[(ab.d == 3) & (ab.beta == 0.0)]
    variants = ["full", "no_similarity", "no_bounds", "no_depth2", "plain_dp"]
    vlabel = {"full": "full", "no_similarity": "− similarity LB", "no_bounds": "− all bounds",
              "no_depth2": "− depth-2 solver", "plain_dp": "plain DP"}
    colors = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac"]       # validated adjacent order
    dss = [d for d in DATASETS if d in set(ab3.dataset)]
    w = 0.16
    for j, (v, col) in enumerate(zip(variants, colors)):
        vals = [ab3[(ab3.dataset == d) & (ab3.variant == v)].time.mean() for d in dss]
        tos = [bool((ab3[(ab3.dataset == d) & (ab3.variant == v)].status == "timeout").any()) for d in dss]
        x = np.arange(len(dss)) + (j - 2) * w
        bars = a3.bar(x, vals, width=w * 0.9, color=col, label=vlabel[v], zorder=3)
        for b, t in zip(bars, tos):
            if t:                                   # hit the time limit: true time is larger
                b.set_hatch("////")
                b.set_edgecolor("white")
    a3.set_yscale("log")
    short = {"tic-tac-toe": "tic-tac-toe", "breast-cancer-wisconsin": "breast-w", "spambase": "spambase",
             "bank-marketing": "bank", "default-credit-card": "default", "letter": "letter"}
    a3.set_xticks(range(len(dss)), [short[d] for d in dss], rotation=25, ha="right")
    a3.set_ylabel("fit time (s, log)")
    a3.set_title("(c) solver ablation, depth 3, β = 0 (hatched = hit 120 s limit)", loc="left")
    a3.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.24),
              handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "runtime.png"))
    plt.close(fig)


def plot_summary_table(summ, costs):
    sub = summ[summ.costs == costs]
    cols = ["accuracy %", "AUC", "exp. cost", "#nodes", "depth", "time (s)"]
    cell, rlabels, shade = [], [], []
    for ds in DATASETS:
        for m in METHODS:
            r = sub[(sub.dataset == ds) & (sub.method == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            rlabels.append(f"{DATA_LABEL[ds].split(' ')[0]} · {METHOD_LABEL[m]}")
            cell.append([f"{100 * r.test_acc_mean:.1f} ± {100 * r.test_acc_std:.1f}",
                         f"{r.test_auc_mean:.3f}", f"{r.test_cost_mean:.2f} ± {r.test_cost_std:.2f}",
                         f"{r.n_nodes_mean:.0f}", f"{r.depth_mean:.1f}", f"{r.train_time_mean:.2f}"])
            shade.append(m in ("optimal_cost", "hybrid"))
    fig, ax = plt.subplots(figsize=(9, 0.24 * len(cell) + 0.8))
    ax.axis("off")
    t = ax.table(cellText=cell, rowLabels=rlabels, colLabels=cols, loc="center", cellLoc="right")
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.15)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor(GRID)
        if i == 0:
            c.set_text_props(color=INK2, weight="bold")
        elif shade[i - 1]:
            c.set_facecolor("#eef5fd")
    ax.set_title(f"Selected models, {costs} costs — mean ± std over 5 seeds (test set); "
                 f"shaded rows = ours", loc="left", fontsize=9)
    fig.savefig(os.path.join(FIGURES, f"summary_{costs}.png"))
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    os.makedirs(FIGURES, exist_ok=True)
    allc = pd.concat([load(m) for m in METHODS], ignore_index=True)
    for col in ("d", "beta", "alpha_frac", "m", "top_depth", "replaced", "frontier_nodes",
                "cost_ratio_vs_greedy"):
        if col not in allc:
            allc[col] = np.nan                      # partial runs
    allc.to_csv(os.path.join(RESULTS, "all_configs.csv"), index=False)
    sel = selected_models(allc)
    sel.to_csv(os.path.join(RESULTS, "selected.csv"), index=False)
    summ = summarize(sel)
    summ.to_csv(os.path.join(RESULTS, "summary.csv"), index=False)
    markdown_tables(summ)
    h2h = head_to_head(sel)
    h2h.to_csv(os.path.join(RESULTS, "head_to_head.csv"), index=False)

    par = pareto_data(allc)
    par.to_csv(os.path.join(RESULTS, "pareto.csv"), index=False)
    for costs in COSTS:
        plot_pareto(par, summ, costs)
        plot_summary_table(summ, costs)

    ws, ab = load("warmstart"), load("ablation")
    ws.to_csv(os.path.join(RESULTS, "warmstart.csv"), index=False)
    ab.to_csv(os.path.join(RESULTS, "ablation.csv"), index=False)
    if not ws.empty and not ab.empty:
        plot_runtime(ws, ab)

    hy = allc[(allc.method == "hybrid") & (allc.status == "ok")]
    hstats = hy.groupby(["costs", "dataset"]).agg(
        configs=("replaced", "size"), frac_configs_with_replacement=("replaced", lambda r: (r > 0).mean()),
        mean_replaced=("replaced", "mean"), mean_frontier=("frontier_nodes", "mean"),
        max_cost_ratio=("cost_ratio_vs_greedy", "max"), min_cost_ratio=("cost_ratio_vs_greedy", "min"))
    hstats["guarantee_holds"] = hstats.max_cost_ratio <= 1 + EPSILON + 1e-9
    hstats.reset_index().to_csv(os.path.join(RESULTS, "hybrid_stats.csv"), index=False)

    # console digest
    pd.set_option("display.width", 200)
    print(summ.pivot_table(index=["costs", "dataset"], columns="method",
                           values=["test_acc_mean", "test_cost_mean"]).round(3).to_string())
    if not ws.empty:
        okw = ws[ws.status == "ok"]
        print("\nwarm start: median time ratio warm/cold",
              (okw.time_warm / okw.time_cold).median().round(3),
              "| median calls ratio", (okw.calls_warm / okw.calls_cold).median().round(3),
              "| same optimum everywhere:", bool(okw.same_optimum.all()))
    print("\nhybrid guarantee on training data:\n", hstats.round(3).to_string())


if __name__ == "__main__":
    main()
