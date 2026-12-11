"""Real test costs (Turney 1995): cost tables, column matching, the loader's
'real' cost setting and experiments/real_costs.py on schema-matched stand-ins."""
import numpy as np
import pandas as pd
import pytest

from costtree import GreedyTree, OptimalTree
from costtree.data import (COST_UNIT, DATASETS, REAL_COST_DATASETS, TURNEY_COSTS, Binarizer,
                           attribute_index, attribute_names, real_attribute_costs)
from costtree.tree import path_costs
from experiments import real_costs as rc


def test_turney_tables_match_the_paper():
    # Turney (1995) Appendix A, standalone costs (spot checks of every price level)
    h = TURNEY_COSTS["heart-cleveland"]
    assert len(h) == 13
    assert (h["chol"], h["fbs"], h["restecg"], h["ca"]) == (7.27, 5.20, 15.50, 100.90)
    assert h["thalach"] == h["thal"] == 102.90
    assert h["exang"] == h["oldpeak"] == h["slope"] == 87.30
    p = TURNEY_COSTS["pima-diabetes"]
    assert len(p) == 8 and p["plas"] == 17.61 and p["insu"] == 22.78
    assert sum(v == 1.0 for v in p.values()) == 6
    hp = TURNEY_COSTS["hepatitis"]
    assert len(hp) == 19 and hp["protime"] == 8.30 and hp["histology"] == 1.00
    assert all(hp[c] == 7.27 for c in ("bilirubin", "alk_phosphate", "sgot", "albumin"))
    for name in REAL_COST_DATASETS:
        assert name in DATASETS


def test_attribute_names_follow_attribute_index():
    names = ["age in [1,2)", "age in [2,3)", "sex=male", "cp=a", "cp=b", "ca=1.0"]
    assert attribute_names(names) == ["age", "sex", "cp", "ca"]
    assert list(attribute_index(names)) == [0, 0, 1, 2, 2, 3]


def test_real_attribute_costs_in_cents_and_case_insensitive():
    names = ["AGE in [7,30)", "AGE in [30,50)", "SEX=male", "PROTIME in [0,40)", "HISTOLOGY=yes"]
    attrs, costs = real_attribute_costs("hepatitis", names)
    assert list(attrs) == [0, 0, 1, 2, 3]
    assert list(costs) == [100, 100, 100, 830, 100]
    assert costs.dtype == np.int64


def test_real_attribute_costs_rejects_unknown_column():
    with pytest.raises(KeyError, match="mystery"):
        real_attribute_costs("pima-diabetes", ["plas in [0,100)", "mystery=1"])


@pytest.mark.parametrize("name", REAL_COST_DATASETS)
def test_every_column_of_the_schema_gets_a_cost(name):
    X, y = rc.synthetic_frame(name, 0)
    assert set(c.lower() for c in X.columns) == set(TURNEY_COSTS[name])
    n, pos_rate = rc._SCHEMA[name][:2]
    assert len(y) == n and abs(y.mean() - pos_rate) < 0.02
    b = Binarizer(seed=0).fit(X)
    attrs, costs = real_attribute_costs(name, b.feature_names_)
    assert attrs.max() + 1 == len(TURNEY_COSTS[name])
    # costs equal within an attribute, and equal to the table
    for a, col in enumerate(attribute_names(b.feature_names_)):
        assert set(costs[attrs == a]) == {round(TURNEY_COSTS[name][col.lower()] * COST_UNIT)}


def test_synthetic_split_shapes_and_solver_accepts_costs():
    s = rc.synthetic_split("heart-cleveland", 1)
    assert s.attributes is not None and len(s.attributes) == s.X_train.shape[1] == len(s.costs)
    assert len(s.y_train) + len(s.y_val) + len(s.y_test) == 303
    m = OptimalTree(max_depth=2, beta=rc.per_cent(0.001)).fit(
        s.X_train, s.y_train, s.costs, attributes=s.attributes)
    g = GreedyTree(lam=1.0).fit(s.X_train, s.y_train, s.costs, attributes=s.attributes)
    for model in (m, g):
        c = path_costs(model.tree_, s.X_train, s.costs, s.attributes).mean() / COST_UNIT
        assert c == pytest.approx(rc.score(model, s)["train_cost"])


def test_per_cent_beta():
    assert rc.per_cent(0.001) == pytest.approx(1e-5)
    # integer J units stay exact on the whole grid
    from costtree import SCALE
    for b in rc.BETAS_DOLLAR + rc.HYBRID_BETAS_DOLLAR:
        x = rc.per_cent(b) * SCALE
        assert abs(x - round(x)) < 1e-6 and round(x) >= 1


def test_large_beta_prefers_cheap_tests():
    """With a price on tests, the exact tree's (attribute-level) cost cannot
    exceed the cost-blind optimum's, and at a huge beta it buys nothing."""
    s = rc.synthetic_split("pima-diabetes", 0)
    kw = dict(attributes=s.attributes)
    plain = OptimalTree(max_depth=2).fit(s.X_train, s.y_train, s.costs, **kw)
    cheap = OptimalTree(max_depth=2, beta=rc.per_cent(0.003)).fit(s.X_train, s.y_train, s.costs, **kw)
    free = OptimalTree(max_depth=2, beta=rc.per_cent(10.0)).fit(s.X_train, s.y_train, s.costs, **kw)
    cost = lambda m: path_costs(m.tree_, s.X_train, s.costs, s.attributes).mean()
    assert cost(cheap) <= cost(plain) + 1e-9
    assert free.n_splits == 0


def test_run_split_small_grid_and_summaries(tmp_path):
    s = rc.synthetic_split("hepatitis", 0)
    df = rc.run_split(s, depths=[2, 3], betas_dollar=[0.001, 0.03], lambdas=[10.0, 0.0],
                      hybrid_betas_dollar=[0.01], caps=[2])
    assert set(df["method"]) == {"cart", "ec45", "optimal_plain", "optimal_cost",
                                 "ec45_pertest", "hybrid"}
    assert (df["status"] == "ok").all()
    # attribute-level cost never exceeds the per-test accounting
    assert (df["train_cost"] <= df["train_cost_test"] + 1e-9).all()
    # the exact optimum of J beats every other tree in the same (beta, alpha=0, m) problem on J
    oc = df[(df["method"] == "optimal_cost") & (df["alpha"] == 0.0)]
    n = len(s.y_train)
    for _, r in oc.iterrows():
        J_opt = (1 - r["train_acc"]) * n + r["beta"] * r["train_cost"] * n
        others = df[(df["status"] == "ok") & (df["depth"] <= r["d"])
                    & df["method"].isin(["ec45", "optimal_plain", "cart"])]
        J_oth = (1 - others["train_acc"]) * n + r["beta"] * others["train_cost"] * n
        assert J_opt <= J_oth.min() + 1e-6
    df.insert(0, "data", "synthetic")
    summary, sel = rc.summarise(df)
    assert set(summary["method"]) == set(rc.MAIN)
    assert (sel.groupby("method").size() == 1).all()
    gaps, h1s = rc.h1(df)
    assert set(gaps["cap"]) == {"none", "2"}
    assert (gaps["n_train"] == n).all()
    capped = gaps[gaps["cap"] == "2"]
    assert capped["feasible"].all()               # Optimal (errors) d=2 always qualifies
    assert (capped["exact_train_acc"] >= capped["greedy_train_acc"] - 1e-9).all()


def test_main_writes_outputs(tmp_path):
    rc.main(["--synthetic", "--datasets", "hepatitis", "--seeds", "0", "--results", str(tmp_path)],
            depths=[2], betas_dollar=[0.001], lambdas=[1.0, 0.0], hybrid_betas_dollar=[0.01], caps=[2])
    for f in ("real_costs_synthetic.csv", "real_costs_synthetic_summary.csv",
              "real_costs_synthetic_h1_gap.csv", "real_costs_synthetic_h1_summary.csv"):
        assert (tmp_path / f).exists()
    assert set(pd.read_csv(tmp_path / "real_costs_synthetic.csv")["data"]) == {"synthetic"}
