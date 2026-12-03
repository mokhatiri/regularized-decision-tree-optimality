"""CART baseline: scikit-learn's tree on the same binary features, converted to
our `Node` structure so that expected cost etc. are measured identically."""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .tree import Node, TreeModel, refit_counts


class CARTTree(TreeModel):
    def __init__(self, max_depth=None, min_samples_leaf=1, ccp_alpha=0.0,
                 criterion="gini", random_state=0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.ccp_alpha = ccp_alpha
        self.criterion = criterion
        self.random_state = random_state

    def fit(self, X, y, costs=None):
        X = self._as_binary(X)
        y_enc = self._encode_labels(y)
        self._set_costs(X.shape[1], costs)
        clf = DecisionTreeClassifier(criterion=self.criterion, max_depth=self.max_depth,
                                     min_samples_leaf=self.min_samples_leaf,
                                     ccp_alpha=self.ccp_alpha, random_state=self.random_state)
        clf.fit(X, y_enc)
        t = clf.tree_

        def convert(i):
            if t.children_left[i] == -1:
                return Node(counts=np.zeros(1, dtype=np.int64))
            # binary feature, threshold 0.5: left <=> feature == 0
            return Node(counts=np.zeros(1, dtype=np.int64), feature=int(t.feature[i]),
                        left=convert(t.children_left[i]), right=convert(t.children_right[i]))

        self.tree_ = refit_counts(convert(0), X, y_enc, len(self.classes_))
        return self
