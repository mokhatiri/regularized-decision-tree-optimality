"""Shared experiment settings: grids, metrics, and the model-selection rule."""
from __future__ import annotations

import math
import os

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

DATASETS = ["tic-tac-toe", "breast-cancer-wisconsin", "spambase",
            "bank-marketing", "default-credit-card", "letter"]
SEEDS = [0, 1, 2, 3, 4]
COSTS = ["unit", "random"]

THETA = 0.005                     # ZG's minimum node mass for splitting
BETAS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
ALPHA_FRACS = [0.0, 0.001]        # alpha = frac * N_train (one split ~ 0.1% accuracy)
LAMBDAS = [1000.0, 300.0, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.0]
EPSILON = 0.1                     # hybrid cost slack
TIME_LIMIT = 900                  # seconds per exact fit


def depths_for(dataset):
    """Depth 4 costs ~4.5 min per fit on spambase (285 binary features): not
    affordable inside the tuning grid, so spambase uses d <= 3 (see REPORT)."""
    return [2, 3] if dataset == "spambase" else [2, 3, 4]


def min_leafs(n_train):
    """m = 1, or ZG's theta expressed as a minimum leaf size."""
    return [1, int(math.ceil(THETA * n_train))]


def metrics(model, split) -> dict:
    out = {}
    for part in ("train", "val", "test"):
        X, y = getattr(split, f"X_{part}"), getattr(split, f"y_{part}")
        proba = model.predict_proba(X)
        pos = int(np.flatnonzero(model.classes_ == 1)[0]) if 1 in model.classes_ else None
        score = proba[:, pos] if pos is not None else np.zeros(len(y))
        out[f"{part}_acc"] = float(np.mean(model.predict(X) == y))
        out[f"{part}_auc"] = float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else np.nan
        out[f"{part}_cost"] = model.expected_cost(X)
    out.update(n_nodes=model.n_nodes, n_splits=model.n_splits, depth=model.depth)
    return out


def select(df, tol=0.01):
    """Model selection on validation data, identical for every method:
    keep configurations within `tol` of the best validation accuracy, then take
    the one with the lowest validation expected cost (ties: higher accuracy,
    then fewer nodes).  This is ZG's tuning philosophy (keep accuracy, cut
    complexity) applied uniformly."""
    ok = df[df["status"] == "ok"]
    if ok.empty:
        return None
    good = ok[ok["val_acc"] >= ok["val_acc"].max() - tol - 1e-12]
    good = good.sort_values(["val_cost", "val_acc", "n_nodes"], ascending=[True, False, True])
    return good.iloc[0]
