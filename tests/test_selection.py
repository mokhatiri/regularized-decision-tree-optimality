"""Tests for experiments/selection.py (cost-sensitive model selection)."""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import selection  # noqa: E402


def candidates(**over):
    base = dict(method="optimal_cost", dataset="bank-marketing", costs="unit", seed=0, status="ok",
                test_acc=0.9, test_auc=0.7, test_cost=1.0, depth=2)
    rows = [
        # name, val_acc, val_auc, val_cost, n_nodes
        dict(name="majority", val_acc=0.883, val_auc=0.50, val_cost=0.0, n_nodes=1),
        dict(name="stump", val_acc=0.890, val_auc=0.60, val_cost=1.0, n_nodes=3),
        dict(name="d2", val_acc=0.895, val_auc=0.75, val_cost=2.0, n_nodes=7),
        dict(name="d4", val_acc=0.8965, val_auc=0.85, val_cost=4.0, n_nodes=31),
        dict(name="deep", val_acc=0.899, val_auc=0.90, val_cost=9.0, n_nodes=501),
        dict(name="failed", val_acc=0.999, val_auc=0.99, val_cost=0.5, n_nodes=3, status="timeout"),
    ]
    return pd.DataFrame([{**base, **r, **over} for r in rows])


def test_j_rule_trades_error_against_cost():
    df = candidates()
    # beta = 0: pure error -> most accurate ok config
    assert selection.select_j(df, 0.0)["name"] == "deep"
    # beta = 0.001: d2 (0.105 + 0.002 = 0.107) beats d4 (0.1035 + 0.004) and deep (0.101 + 0.009)
    assert selection.select_j(df, 0.001)["name"] == "d2"
    # beta = 0.01: the majority leaf (0.117) beats the stump (0.110 + 0.01 = 0.120)
    assert selection.select_j(df, 0.01)["name"] == "majority"


def test_j_rule_ignores_failed_fits_and_breaks_ties_by_cost():
    df = candidates()
    assert selection.select_j(df, 0.0)["status"] == "ok"
    tie = pd.DataFrame([dict(status="ok", val_acc=0.9, val_cost=2.0, n_nodes=5, name="a"),
                        dict(status="ok", val_acc=0.9, val_cost=1.0, n_nodes=9, name="b")])
    assert selection.select_j(tie, 0.0)["name"] == "b"
    assert selection.select_j(candidates(status="timeout"), 0.01) is None


def test_auc_budget_rule():
    df = candidates()
    r = selection.select_auc_budget(df, 4.0)
    assert r["name"] == "d4" and bool(r["within_budget"])
    assert selection.select_auc_budget(df, 2.0)["name"] == "d2"
    assert selection.select_auc_budget(df, 100.0)["name"] == "deep"
    assert "val_auc_" not in r.index


def test_auc_budget_falls_back_to_cheapest_when_nothing_fits():
    df = candidates()
    df = df[df.name.isin(["d4", "deep"])]
    r = selection.select_auc_budget(df, 2.0)
    assert r["name"] == "d4" and not bool(r["within_budget"])


def test_auc_budget_nan_auc_counts_as_chance():
    df = pd.DataFrame([dict(status="ok", val_auc=np.nan, val_cost=1.0, n_nodes=3, name="nan"),
                       dict(status="ok", val_auc=0.55, val_cost=2.0, n_nodes=3, name="weak")])
    assert selection.select_auc_budget(df, 5.0)["name"] == "weak"


def test_budget_scales_with_cost_setting():
    rm = selection.rules()
    df = candidates(costs="random")
    df.loc[df.name == "d4", "val_cost"] = 4 * 5.5          # fits k=4 only with the random scaling
    df.loc[df.name == "deep", "val_cost"] = 50.0
    assert rm["auc_budget4"][1](df, "random")["name"] == "d4"
    assert rm["auc_budget4"][1](df, "unit")["name"] == "d2"


def test_select_all_summary_and_tables_cover_every_rule_and_method():
    df = pd.concat([candidates(method=m, seed=s) for m in ("ec45", "optimal_cost") for s in (0, 1)],
                   ignore_index=True)
    sel = selection.select_all(df)
    rule_names = set(selection.rules())
    assert set(sel.rule) == rule_names
    assert len(sel) == len(rule_names) * 2 * 2
    # the main rule matches common.select: within 1 pt of 0.899 -> cheapest is the stump (0.890)
    acc = sel[sel.rule == "acc"]
    assert set(acc.name) == {"stump"}
    summ = selection.summarize(sel)
    assert (summ.n_seeds == 2).all()
    budget = summ[summ.rule == "auc_budget2"]
    assert np.allclose(budget.within_budget_mean, 1.0)
    assert summ[summ.rule == "acc"].within_budget_mean.isna().all()
    md = selection.markdown_rule(summ, "auc_budget2", "test rule")
    assert "bank-marketing" in md and "EC4.5 (ZG)" in md and "2/2" in md
    comp = selection.comparison_table(summ)
    for r in rule_names:
        assert f"`{r}`" in comp
    assert "Optimal-J (ours)" in comp and math.isfinite(summ.test_auc_mean.iloc[0])
