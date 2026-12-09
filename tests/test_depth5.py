"""Tests for experiments/depth5.py and the depth-5 reference pool in h1_gap.py."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from costtree import OptimalTree  # noqa: E402
from costtree.data import Split  # noqa: E402
from experiments import depth5, h1_gap  # noqa: E402


def loader(name, seed, costs):
    """Small deterministic data where depth 5 can beat depth 4 (5-way parity)."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(400, 7))
    y = (X[:, :5].sum(axis=1) % 2).astype(int)
    y[rng.random(400) < 0.03] ^= 1
    c = np.ones(7) if costs == "unit" else np.arange(1, 8, dtype=float)
    return Split(name=name, seed=seed, X_train=X[:280], y_train=y[:280], X_val=X[280:320],
                 y_val=y[280:320], X_test=X[320:], y_test=y[320:],
                 feature_names=[f"f{i}" for i in range(7)], costs=c)


def test_grid_sizes_and_depth():
    small = list(depth5.grid("breast-cancer-wisconsin", 489))
    big = list(depth5.grid("bank-marketing", 31647))
    assert len(small) == 12 and {c["m"] for c in small} == {1, 3}
    assert len(big) == 2 and {c["beta"] for c in big} == set(depth5.BIG_BETAS)
    assert all(c["d"] == 5 and c["alpha"] == 0.0 for c in small + big)


def test_run_task_matches_direct_fit_and_is_resumable(tmp_path):
    out, status = depth5.run_task("bank-marketing", 0, "unit", results=str(tmp_path), loader=loader)
    assert status == "done"
    df = pd.read_csv(out)
    assert len(df) == 2 and (df["status"] == "ok").all()
    assert (df["method"] == "optimal_cost").all() and (df["d"] == 5).all()
    sp = loader("bank-marketing", 0, "unit")
    m = OptimalTree(max_depth=5, beta=0.0003).fit(sp.X_train, sp.y_train, sp.costs)
    row = df[df["beta"] == 0.0003].iloc[0]
    assert row["train_J_per_example"] == pytest.approx(m.objective_ / len(sp.y_train))
    assert row["train_acc"] == pytest.approx(np.mean(m.predict(sp.X_train) == sp.y_train))
    assert depth5.run_task("bank-marketing", 0, "unit", results=str(tmp_path), loader=loader)[1] == "cached"


def test_timeouts_and_budget_are_recorded_not_hidden(tmp_path):
    out, _ = depth5.run_task("breast-cancer-wisconsin", 0, "unit", results=str(tmp_path),
                             time_limit=1e-9, task_budget=1e-9, loader=loader)
    df = pd.read_csv(out)
    assert len(df) == 12
    assert set(df["status"]) <= {"timeout", "skipped"} and "skipped" in set(df["status"])
    assert "train_acc" not in df or df["train_acc"].isna().all()


def _all_configs(tmp_path):
    """all_configs-style rows (d <= 4 Optimal-J and EC4.5) for the loader data."""
    from experiments.common import metrics
    from costtree import GreedyTree
    rows = []
    for seed in (0, 1):
        sp = loader("bank-marketing", seed, "unit")
        for d in (2, 4):
            m = OptimalTree(max_depth=d, beta=0.0003).fit(sp.X_train, sp.y_train, sp.costs)
            rows.append(dict(method="optimal_cost", dataset="bank-marketing", seed=seed, costs="unit",
                             d=d, beta=0.0003, alpha_frac=0.0, alpha=0.0, m=1, status="ok",
                             **metrics(m, sp)))
        g = GreedyTree(lam=0.0, criterion="entropy", theta=0.005, max_depth=4).fit(sp.X_train, sp.y_train, sp.costs)
        rows.append(dict(method="ec45", dataset="bank-marketing", seed=seed, costs="unit", lam=0.0,
                         status="ok", **metrics(g, sp)))
    pd.DataFrame(rows).to_csv(tmp_path / "all_configs.csv", index=False)


def test_summary_and_h1_pool_use_depth5(tmp_path):
    _all_configs(tmp_path)
    for seed in (0, 1):
        depth5.run_task("bank-marketing", seed, "unit", results=str(tmp_path), loader=loader)
    s = depth5.write_outputs(str(tmp_path))
    assert (tmp_path / "depth5.csv").exists() and (tmp_path / "depth5_summary.csv").exists()
    r = s.iloc[0]
    assert r["seeds"] == 2 and r["fits_ok"] == 4 and r["fits_timeout"] == 0
    # 5-way parity: depth 5 fits the training data better than depth 4
    assert r["best_train_acc_d5"] > r["best_train_acc_d4"]

    # h1_gap: the depth-5 rows enter the pool, and max_exact_depth=4 removes them
    _, ex5 = h1_gap.load_uncapped(str(tmp_path))
    _, ex4 = h1_gap.load_uncapped(str(tmp_path), max_exact_depth=4)
    assert (ex5["d"] == 5).sum() == 4 and (ex4["d"] <= 4).all()
    g5 = h1_gap.build(str(tmp_path))
    g4 = h1_gap.build(str(tmp_path), max_exact_depth=4)
    cmp = h1_gap.compare_depths(g4, g5)
    row = cmp.iloc[0]
    assert row["seeds_feasible_d5"].split("/")[0] >= row["seeds_feasible_d4"].split("/")[0]
    # a bigger pool can only lower the reference cost, so the gap never shrinks
    both = g4.merge(g5, on=["dataset", "costs", "seed", "cap", "lam"], suffixes=("_4", "_5"))
    both = both[both["feasible_4"] & both["feasible_5"]]
    assert len(both) > 0
    assert (both["gap_train_5"] >= both["gap_train_4"] - 1e-12).all()


def test_no_depth5_files_means_unchanged_pool(tmp_path):
    _all_configs(tmp_path)
    assert h1_gap.load_depth5(str(tmp_path)).empty
    assert depth5.write_outputs(str(tmp_path)) is None
    _, ex = h1_gap.load_uncapped(str(tmp_path))
    assert (ex["d"] <= 4).all()


def test_compare_depths_counts_by_hand():
    from tests.test_h1_gap import exact_frame, greedy_frame
    greedy = h1_gap.mark_selected(greedy_frame()[lambda g: g["cap"].isna()].reset_index(drop=True))
    ex4 = exact_frame()
    d5 = dict(method="optimal_cost", dataset="tic-tac-toe", costs="unit", seed=0, status="ok", d=5,
              beta=0.0003, m=1, train_acc=0.999, train_cost=2.5, test_acc=0.8, test_cost=2.5,
              n_nodes=40, depth=5)
    ex5 = pd.concat([ex4, pd.DataFrame([d5])], ignore_index=True)
    g4, g5 = h1_gap.gap_rows(greedy, ex4), h1_gap.gap_rows(greedy, ex5)
    sel_lam = greedy.loc[greedy["selected"], "lam"].iloc[0]
    row = h1_gap.compare_depths(g4, g5).iloc[0]
    assert row["seeds_ref_is_d5"] == 1 and row["seeds_feasible_d5"] == "1/1"
    if sel_lam == 10.0:      # acc 0.90: d<=4 reference costs 3.0, d=5 reference 2.5
        assert row["gap_median_d4"] == pytest.approx(2.0) and row["gap_median_d5"] == pytest.approx(2.4)
        assert row["seeds_gap_increased"] == 1
    else:                    # acc 0.999: infeasible at d<=4, defined at d=5
        assert row["seeds_feasible_d4"] == "0/1" and row["gap_median_d5"] == pytest.approx(7.0 / 2.5)


def test_hashed_cache_keys_give_identical_results():
    """The 128-bit digest cache keys change memory only: same J, tree and
    search statistics as raw-bytes keys."""
    from costtree.optimal import _Solver
    from costtree.data import merge_rows
    from costtree.objective import Objective
    rng = np.random.default_rng(5)
    for trial in range(40):
        n, F = int(rng.integers(40, 200)), int(rng.integers(4, 9))
        X = rng.integers(0, 2, size=(n, F)).astype(np.uint8)
        y = ((X[:, 0] ^ X[:, 2]) | (rng.random(n) < 0.2)).astype(int)
        Xu, Cu = merge_rows(X, y, 2)
        obj = Objective(float(rng.choice([0, 1])), float(rng.choice([0, 0.01])), int(rng.choice([1, 3])),
                        rng.integers(1, 11, size=F))
        d = int(rng.integers(2, 6))
        out = []
        for hashed in (True, False):
            s = _Solver(Xu, Cu, obj, use_depth2=bool(trial % 2))
            s.hash_keys = hashed
            res = s.solve(np.arange(len(Xu)), d, obj.leaf_value(Cu.sum(axis=0)))
            out.append((res[0], repr(res[1]), dict(s.stats), len(s.cache)))
        assert out[0] == out[1]
