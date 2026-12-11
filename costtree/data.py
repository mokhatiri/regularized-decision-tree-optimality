"""Data loading, binarisation (as in Zhang & Gionis 2023), row merging and costs.

Pipeline for one dataset and one random seed:

    load (OpenML) -> stratified 70/10/20 split -> impute -> binarise (fit on train)
    (cost_setting "real": Turney's published test costs, see TURNEY_COSTS)
    -> uint8 binary matrices + per-binary-feature test costs

Binarisation follows ZG's `gen-data.ipynb`:
  * categorical columns, and numeric columns with <= 5 distinct values, are
    one-hot encoded (a 2-level column becomes a single 0/1 column);
  * other numeric columns are cut into 5 bins (k-means, or quantile) and
    one-hot encoded, giving binary tests "x in bin j".
Unlike ZG (who binarise before splitting), every transformation here is fitted
on the training part only, so validation/test data never leak into the bins.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer

N_BINS = 5
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))  # silence a joblib warning on Windows
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")

# name -> OpenML data id (+ optional binarisation of the target)
DATASETS = {
    "tic-tac-toe": dict(data_id=50),
    "breast-cancer-wisconsin": dict(data_id=15),          # OpenML name: breast-w
    "spambase": dict(data_id=44),
    "bank-marketing": dict(data_id=1461),
    "default-credit-card": dict(data_id=42477),           # default-of-credit-card-clients
    # 26 classes are far too many for leaves of a depth<=4 tree; we use the
    # standard binary variant "letter.p2" (A-M vs N-Z, Caruana & Niculescu-Mizil 2006).
    "letter": dict(data_id=6, positive=list("ABCDEFGHIJKLM")),
    # Medical datasets with published per-test costs (Turney 1995, see TURNEY_COSTS).
    # heart-c = UCI Cleveland heart disease (303 rows); class 1 = any narrowing (num > 0).
    "heart-cleveland": dict(data_id=49, positive=[">50_1", ">50_2", ">50_3", ">50_4"]),
    "hepatitis": dict(data_id=55),                         # 155 rows; 1 = DIE (minority)
    "pima-diabetes": dict(data_id=37),                     # 768 rows; 1 = tested_positive
}

# --------------------------------------------------------------------------
# Real test costs
# --------------------------------------------------------------------------
# Turney, P. D. (1995). Cost-sensitive classification: empirical evaluation of a
# hybrid genetic decision tree induction algorithm. JAIR 2, 369-409
# (Appendix A, Tables 17, 19, 21), distributed with the UCI data sets as
# <name>/costs/<name>.cost.  Costs are Canadian dollars from the Ontario Health
# Insurance Program fee schedule, for each test *considered individually*: we use
# these standalone ("full") costs and ignore Turney's group discounts
# (<name>.expense / .group: tests sharing a blood draw or an exercise test cost
# less after the first one), so the true cost of a tree is never above ours.
# Keys are the OpenML column names (case-insensitive).
TURNEY_COSTS = {
    "heart-cleveland": {
        "age": 1.00, "sex": 1.00, "cp": 1.00, "trestbps": 1.00,
        "chol": 7.27, "fbs": 5.20,                 # blood tests (group A)
        "restecg": 15.50,
        "thalach": 102.90, "thal": 102.90,         # group B (thallium scan)
        "exang": 87.30, "oldpeak": 87.30, "slope": 87.30,   # group C (exercise test)
        "ca": 100.90,                              # fluoroscopy
    },
    "hepatitis": {
        "age": 1.00, "sex": 1.00, "steroid": 1.00, "antivirals": 1.00, "fatigue": 1.00,
        "malaise": 1.00, "anorexia": 1.00, "liver_big": 1.00, "liver_firm": 1.00,
        "spleen_palpable": 1.00, "spiders": 1.00, "ascites": 1.00, "varices": 1.00,
        "bilirubin": 7.27, "alk_phosphate": 7.27, "sgot": 7.27, "albumin": 7.27,
        "protime": 8.30,
        "histology": 1.00,     # Turney prices the yes/no question, not the biopsy
    },
    "pima-diabetes": {
        "preg": 1.00, "plas": 17.61, "pres": 1.00, "skin": 1.00, "insu": 22.78,
        "mass": 1.00, "pedi": 1.00, "age": 1.00,
    },
}
REAL_COST_DATASETS = list(TURNEY_COSTS)
COST_UNIT = 100        # solver costs must be integers: real costs are stored in cents


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _openml_parquet_fallback(data_id: int):
    """Some OpenML datasets are no longer served as ARFF (404); fetch the
    parquet file referenced in OpenML's own dataset description instead."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"openml_{data_id}.pq")
    meta_path = os.path.join(CACHE_DIR, f"openml_{data_id}.json")
    if not os.path.exists(meta_path):
        with urllib.request.urlopen(f"https://api.openml.org/api/v1/json/data/{data_id}") as r:
            meta = json.load(r)["data_set_description"]
        with open(meta_path, "w") as f:
            json.dump(meta, f)
    with open(meta_path) as f:
        meta = json.load(f)
    if not os.path.exists(path):
        urllib.request.urlretrieve(meta["parquet_url"], path)
    df = pd.read_parquet(path)
    drop = []
    for key in ("row_id_attribute", "ignore_attribute"):
        v = meta.get(key)
        if v:
            drop += v if isinstance(v, list) else [v]
    target = meta["default_target_attribute"]
    df = df.drop(columns=[c for c in drop if c in df.columns])
    return df.drop(columns=[target]), df[target]


def load_raw(name: str):
    """Return (features DataFrame, target Series with binary 0/1 labels)."""
    spec = DATASETS[name]
    from sklearn.datasets import fetch_openml
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bunch = fetch_openml(data_id=spec["data_id"], as_frame=True, parser="auto",
                                 data_home=os.path.join(CACHE_DIR, "sklearn"))
        X, y = bunch.data, bunch.target
    except Exception:
        X, y = _openml_parquet_fallback(spec["data_id"])

    y = y.astype(str)
    if "positive" in spec:
        y = y.isin(spec["positive"]).astype(int)
    else:
        # binary datasets: the minority class becomes 1
        minority = y.value_counts().idxmin()
        y = (y == minority).astype(int)
    return X.reset_index(drop=True), y.reset_index(drop=True).to_numpy()


# --------------------------------------------------------------------------
# Binarisation
# --------------------------------------------------------------------------
@dataclass
class Binarizer:
    """Fit on training data; maps any frame with the same columns to {0,1}."""

    n_bins: int = N_BINS
    strategy: str = "kmeans"          # 'kmeans' (ZG) or 'quantile'
    seed: int = 0
    categorical_: list = field(default_factory=list)
    numeric_: list = field(default_factory=list)
    fill_: dict = field(default_factory=dict)
    levels_: dict = field(default_factory=dict)
    disc_: object = None
    feature_names_: list = field(default_factory=list)

    def fit(self, df: pd.DataFrame):
        for c in df.columns:
            col = df[c]
            is_cat = isinstance(col.dtype, pd.CategoricalDtype) or col.dtype == object
            if is_cat or col.nunique(dropna=True) <= self.n_bins:
                self.categorical_.append(c)
                mode = col.mode(dropna=True)
                self.fill_[c] = mode.iloc[0] if len(mode) else "missing"
                self.levels_[c] = sorted(col.fillna(self.fill_[c]).astype(str).unique())
            else:
                self.numeric_.append(c)
                self.fill_[c] = float(col.median())

        names = []
        for c in self.categorical_:
            lv = self.levels_[c]
            if len(lv) == 2:
                names.append(f"{c}={lv[1]}")
            elif len(lv) > 2:
                names += [f"{c}={v}" for v in lv]
        if self.numeric_:
            num = self._numeric_matrix(df)
            self.disc_ = KBinsDiscretizer(n_bins=self.n_bins, encode="onehot-dense",
                                          strategy=self.strategy, subsample=None,
                                          random_state=self.seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # bins too small are dropped by sklearn
                self.disc_.fit(num)
            for c, edges in zip(self.numeric_, self.disc_.bin_edges_):
                names += [f"{c} in [{edges[j]:.3g},{edges[j + 1]:.3g})" for j in range(len(edges) - 1)]
        self.feature_names_ = names
        return self

    def _numeric_matrix(self, df):
        return np.column_stack([df[c].astype(float).fillna(self.fill_[c]).to_numpy()
                                for c in self.numeric_])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks = []
        for c in self.categorical_:
            vals = df[c].astype(object).where(df[c].notna(), self.fill_[c]).astype(str).to_numpy()
            lv = self.levels_[c]
            if len(lv) == 2:
                blocks.append((vals == lv[1])[:, None])
            elif len(lv) > 2:
                blocks.append(np.stack([vals == v for v in lv], axis=1))
        if self.numeric_:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                blocks.append(self.disc_.transform(self._numeric_matrix(df)) > 0.5)
        return np.hstack(blocks).astype(np.uint8)


# --------------------------------------------------------------------------
# Costs and row merging
# --------------------------------------------------------------------------
def make_costs(n_features: int, setting: str = "unit", seed: int = 0) -> np.ndarray:
    """Per-binary-test costs: all 1 ('unit'), or i.i.d. integers in {1..10}
    ('random', fixed seed) as in ZG's non-uniform cost experiments."""
    if setting == "unit":
        return np.ones(n_features, dtype=np.int64)
    if setting == "random":
        return np.random.default_rng(seed).integers(1, 11, size=n_features).astype(np.int64)
    raise ValueError(setting)


def attribute_index(feature_names) -> np.ndarray:
    """Attribute id of every binary test, from the Binarizer's feature names.

    'col in [lo,hi)' (k-means bin) and 'col=value' (one-hot level, or the
    single test of a binary column) both belong to attribute 'col'.  Ids are
    numbered in order of first appearance.
    """
    ids, out = {}, []
    for name in feature_names:
        m = re.match(r"^(.*) in \[[^\[\]]*\)$", name)
        col = m.group(1) if m else name.split("=", 1)[0]
        out.append(ids.setdefault(col, len(ids)))
    return np.asarray(out, dtype=np.int64)


def make_attribute_costs(attributes: np.ndarray, setting: str = "unit", seed: int = 0) -> np.ndarray:
    """Per-test cost vector for attribute-level costs: one cost per attribute
    (1, or i.i.d. integers in {1..10} for 'random'), copied to all its tests."""
    attributes = np.asarray(attributes)
    per_attr = make_costs(int(attributes.max()) + 1, setting, seed)
    return per_attr[attributes]


def attribute_names(feature_names) -> list:
    """Original column name of every attribute id of `attribute_index`."""
    names = {}
    for name, a in zip(feature_names, attribute_index(feature_names)):
        m = re.match(r"^(.*) in \[[^\[\]]*\)$", name)
        names.setdefault(int(a), m.group(1) if m else name.split("=", 1)[0])
    return [names[a] for a in range(len(names))]


def real_attribute_costs(name: str, feature_names):
    """(attributes, costs) for a dataset with published test costs.

    `costs[f]` is the Turney cost of test f's original column in cents
    (COST_UNIT per dollar), equal for all tests of one column, so the vector
    serves both accountings: per-test (every binary test pays) and
    attribute-level (`attributes`; each column paid once per path).
    Raises KeyError if a column has no published cost.
    """
    table = {k.lower(): v for k, v in TURNEY_COSTS[name].items()}
    attributes = attribute_index(feature_names)
    cols = attribute_names(feature_names)
    missing = [c for c in cols if c.lower() not in table]
    if missing:
        raise KeyError(f"{name}: no published cost for column(s) {missing}")
    per_attr = np.array([int(round(table[c.lower()] * COST_UNIT)) for c in cols], dtype=np.int64)
    return attributes, per_attr[attributes]


def merge_rows(X: np.ndarray, y: np.ndarray, n_classes: int):
    """Merge identical feature vectors.

    Returns (Xu, Cu) with Xu[i] the i-th distinct row and Cu[i, c] the number of
    examples of class c having that row.  Merging is lossless for every
    quantity in J (errors, costs, leaf sizes are all weighted sums).
    """
    Xu, inverse = np.unique(X, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    Cu = np.zeros((Xu.shape[0], n_classes), dtype=np.int64)
    np.add.at(Cu, (inverse, y), 1)
    return Xu.astype(np.uint8), Cu


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
@dataclass
class Split:
    name: str
    seed: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list
    costs: np.ndarray
    attributes: np.ndarray | None = None    # set for cost_setting='real'


def load_split(name: str, seed: int, cost_setting: str = "unit",
               strategy: str = "kmeans", max_train: int | None = None) -> Split:
    """70/10/20 stratified split for `seed`, binarised on the training part.

    `max_train`: optional stratified subsample of the training part (only used
    if a dataset is too large for the exact solver; reported when used).
    """
    cache = os.path.join(CACHE_DIR, f"{name}_{strategy}_s{seed}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        parts = {k: z[k] for k in z.files}
        names = list(parts.pop("feature_names"))
    else:
        X, y = load_raw(name)
        idx = np.arange(len(y))
        i_tr, i_rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
        i_val, i_te = train_test_split(i_rest, test_size=2 / 3, stratify=y[i_rest], random_state=seed)
        b = Binarizer(strategy=strategy, seed=seed).fit(X.iloc[i_tr])
        parts = dict(X_train=b.transform(X.iloc[i_tr]), y_train=y[i_tr],
                     X_val=b.transform(X.iloc[i_val]), y_val=y[i_val],
                     X_test=b.transform(X.iloc[i_te]), y_test=y[i_te])
        names = b.feature_names_
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez_compressed(cache, feature_names=np.array(names, dtype=object), **parts)

    if max_train is not None and len(parts["y_train"]) > max_train:
        keep, _ = train_test_split(np.arange(len(parts["y_train"])), train_size=max_train,
                                   stratify=parts["y_train"], random_state=seed)
        keep = np.sort(keep)
        parts["X_train"], parts["y_train"] = parts["X_train"][keep], parts["y_train"][keep]

    attributes = None
    if cost_setting == "real":
        # Turney's published costs (cents), per column; see real_attribute_costs
        attributes, costs = real_attribute_costs(name, names)
    else:
        costs = make_costs(len(names), cost_setting, seed=1000 + seed)
    return Split(name=name, seed=seed, feature_names=names, costs=costs,
                 attributes=attributes, **parts)
