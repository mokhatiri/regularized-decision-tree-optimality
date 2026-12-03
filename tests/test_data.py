"""Binarisation, row merging and costs (offline: synthetic frames only)."""
import numpy as np
import pandas as pd

from costtree.data import Binarizer, make_costs, merge_rows


def frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "num": rng.normal(size=n),
        "few": rng.integers(0, 3, size=n),                         # <= 5 values -> categorical
        "cat": pd.Categorical(rng.choice(["a", "b", "c", "d"], size=n)),
        "bin": pd.Categorical(rng.choice(["yes", "no"], size=n)),
    })
    df.loc[::17, "num"] = np.nan
    df.loc[::19, "cat"] = np.nan
    return df


def test_binarizer_one_hot_and_bins():
    df = frame()
    b = Binarizer(strategy="kmeans").fit(df)
    Z = b.transform(df)
    assert Z.dtype == np.uint8 and set(np.unique(Z)) <= {0, 1}
    assert Z.shape[1] == len(b.feature_names_) == 5 + 3 + 4 + 1
    # one-hot groups: exactly one active bin / level per row
    assert np.all(Z[:, :3].sum(axis=1) == 1)                 # 'few' (3 levels)
    assert np.all(Z[:, 3:7].sum(axis=1) == 1)                # 'cat' (4 levels)
    assert np.all(Z[:, 8:].sum(axis=1) == 1)                 # 5 numeric bins
    # unseen category at test time -> all-zero group, no crash
    df2 = df.copy()
    df2["cat"] = pd.Categorical(["zzz"] * len(df2))
    assert np.all(b.transform(df2)[:, 3:7] == 0)


def test_quantile_strategy():
    df = frame()
    Z = Binarizer(strategy="quantile").fit(df).transform(df)
    counts = Z[:, -5:].sum(axis=0)
    assert counts.min() > 0.1 * len(df)                      # quantile bins are balanced


def test_merge_rows_is_lossless():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, size=(500, 4)).astype(np.uint8)
    y = rng.integers(0, 3, size=500)
    Xu, Cu = merge_rows(X, y, 3)
    assert len(Xu) == len(np.unique(X, axis=0))
    assert Cu.sum() == 500
    for i, row in enumerate(Xu):
        mask = np.all(X == row, axis=1)
        assert np.array_equal(np.bincount(y[mask], minlength=3), Cu[i])


def test_costs():
    assert np.all(make_costs(7, "unit") == 1)
    c = make_costs(50, "random", seed=3)
    assert np.array_equal(c, make_costs(50, "random", seed=3))
    assert c.min() >= 1 and c.max() <= 10
