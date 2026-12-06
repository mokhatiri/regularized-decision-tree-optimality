"""Tests for experiments/h1_gap.py (H1: RIR's measured approximation gap)."""
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import h1_gap  # noqa: E402


def exact_frame():
    base = dict(dataset="tic-tac-toe", costs="unit", seed=0, status="ok", test_acc=0.8)
    rows = [
        dict(method="optimal_plain", d=2, train_acc=0.80, train_cost=2.0, test_cost=2.0, n_nodes=7, depth=2),
        dict(method="optimal_cost", d=2, beta=0.01, m=1, train_acc=0.75, train_cost=1.0, test_cost=1.0, n_nodes=3, depth=1),
        dict(method="optimal_cost", d=4, beta=0.001, m=1, train_acc=0.90, train_cost=3.0, test_cost=3.2, n_nodes=15, depth=4),
        dict(method="optimal_cost", d=4, beta=0.0003, m=1, train_acc=0.95, train_cost=3.9, test_cost=4.0, n_nodes=31, depth=4),
        dict(method="optimal_cost", d=4, beta=0.1, m=1, train_acc=0.99, train_cost=0.5, test_cost=0.5, n_nodes=3, depth=1,
             status="timeout"),
    ]
    return pd.DataFrame([{**base, **r} for r in rows])


def greedy_frame():
    base = dict(dataset="tic-tac-toe", costs="unit", seed=0, status="ok", val_acc=0.8, val_cost=5.0,
                test_acc=0.8, depth=7, n_nodes=40)
    rows = [
        dict(lam=10.0, cap=np.nan, train_acc=0.90, train_cost=6.0, test_cost=6.4),   # ref: d=4 cost 3
        dict(lam=1.0, cap=np.nan, train_acc=0.999, train_cost=7.0, test_cost=7.0),   # infeasible
        dict(lam=1.0, cap=2, train_acc=0.78, train_cost=3.0, test_cost=3.0, depth=2),  # ref: d=2 cost 2
    ]
    return pd.DataFrame([{**base, **r} for r in rows])


def test_cheapest_exact_picks_cheapest_accurate_enough_tree():
    ref = h1_gap.cheapest_exact(exact_frame(), 0.85)
    assert ref["train_cost"] == 3.0 and ref["d"] == 4


def test_cheapest_exact_ignores_failed_fits_and_respects_cap():
    ex = exact_frame()
    # the 0.99-accurate, cost-0.5 tree timed out: it must not be used
    assert h1_gap.cheapest_exact(ex, 0.97) is None
    # with cap 2 only the d=2 trees qualify
    ref = h1_gap.cheapest_exact(ex, 0.78, cap=2)
    assert ref["method"] == "optimal_plain" and ref["train_cost"] == 2.0
    assert h1_gap.cheapest_exact(ex, 0.85, cap=2) is None
    # with no accuracy requirement the cheapest tree overall wins
    assert h1_gap.cheapest_exact(ex, 0.0)["train_cost"] == 1.0


def test_equal_accuracy_counts_as_feasible():
    ref = h1_gap.cheapest_exact(exact_frame(), 0.90)
    assert ref["train_cost"] == 3.0


def test_ratio_edge_cases():
    assert h1_gap._ratio(6.0, 3.0) == 2.0
    assert h1_gap._ratio(0.0, 0.0) == 1.0
    assert math.isinf(h1_gap._ratio(1.0, 0.0))


def test_gap_rows_computes_gap_and_flags_infeasible():
    out = h1_gap.gap_rows(greedy_frame(), exact_frame())
    assert len(out) == 3
    full = out[(out["cap"] == "none") & (out["lam"] == 10.0)].iloc[0]
    assert full["feasible"] and full["gap_train"] == pytest.approx(2.0)
    assert full["gap_test"] == pytest.approx(2.0)
    assert full["ln_n"] == pytest.approx(math.log(670))
    assert full["gap_over_ln_n"] == pytest.approx(2.0 / math.log(670))
    infeasible = out[(out["cap"] == "none") & (out["lam"] == 1.0)].iloc[0]
    assert not infeasible["feasible"] and np.isnan(infeasible["gap_train"])
    capped = out[out["cap"] == "2"].iloc[0]
    assert capped["exact_d"] == 2 and capped["gap_train"] == pytest.approx(1.5)


def test_mark_selected_one_per_cap_group():
    g = h1_gap.mark_selected(greedy_frame())
    # uncapped group (2 configs) and capped group (1 config): one selected each
    assert g["selected"].sum() == 2
    assert g.loc[g["cap"].isna(), "selected"].sum() == 1


def test_summarise_counts_feasible_seeds():
    gaps = h1_gap.gap_rows(h1_gap.mark_selected(greedy_frame()), exact_frame())
    s = h1_gap.summarise(gaps)
    assert set(s["cap"]) == {"none", "2"}
    row = s[s["cap"] == "2"].iloc[0]
    assert row["seeds_feasible"] == "1/1" and row["gap_sel_median"] == pytest.approx(1.5)


def test_run_capped_with_synthetic_loader(tmp_path):
    """The capped-EC4.5 runner writes one resumable CSV per seed whose trees
    respect the cap; optimal_plain at the same cap is then always a feasible
    reference (it is the most accurate depth <= d tree)."""
    from costtree.data import Split
    from costtree.optimal import OptimalTree
    from experiments.common import metrics

    def loader(name, seed, costs):
        rng = np.random.default_rng(seed)          # same data on every call
        X = rng.integers(0, 2, size=(120, 6))
        y = (X[:, 0] ^ X[:, 1]) | (rng.random(120) < 0.1)
        y = y.astype(int)
        c = np.arange(1, 7, dtype=float)
        return Split(name=name, seed=seed, X_train=X[:80], y_train=y[:80], X_val=X[80:100],
                     y_val=y[80:100], X_test=X[100:], y_test=y[100:],
                     feature_names=[f"f{i}" for i in range(6)], costs=c)

    written = h1_gap.run_capped(datasets=["tic-tac-toe"], caps=[2, 3], seeds=[0],
                                results=str(tmp_path), loader=loader)
    assert len(written) == 2                                  # unit + random
    df = pd.read_csv(written[0])
    assert set(df["cap"]) == {2, 3} and (df["depth"] <= df["cap"]).all()
    assert h1_gap.run_capped(datasets=["tic-tac-toe"], caps=[2, 3], seeds=[0],
                             results=str(tmp_path), loader=loader) == []   # resumable

    split = loader("tic-tac-toe", 0, "unit")
    exact_rows = []
    for d in (2, 3):
        m = OptimalTree(max_depth=d).fit(split.X_train, split.y_train, split.costs)
        exact_rows.append(dict(method="optimal_plain", dataset="tic-tac-toe", seed=0, costs="unit",
                               d=d, status="ok", **metrics(m, split)))
    greedy = h1_gap.mark_selected(pd.read_csv(written[0]) if "unit" in written[0]
                                  else pd.read_csv(written[1]))
    gaps = h1_gap.gap_rows(greedy, pd.DataFrame(exact_rows))
    assert gaps["feasible"].all()


def test_plot_writes_png(tmp_path):
    gaps = h1_gap.gap_rows(h1_gap.mark_selected(greedy_frame()), exact_frame())
    path = tmp_path / "fig" / "h1.png"
    h1_gap.plot(gaps, str(path))
    assert path.exists() and path.stat().st_size > 0
