"""The model: an XGBoost ensemble unpacked into flat arrays, plus the one tree walk
that all three algorithms share. Sharing it keeps the speed comparison fair: the
algorithms differ only in *which* walks they do, not in how fast a walk is.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit


class Nodes(NamedTuple):
    """Every node of every tree, one array entry per node. Child ids are global."""

    feature: np.ndarray       # which feature the question is about
    threshold: np.ndarray     # the question is "x[feature] < threshold?"
    left: np.ndarray          # next node if yes (-1 marks a leaf)
    right: np.ndarray         # next node if no
    default_left: np.ndarray  # where a missing value goes
    leaf: np.ndarray          # the leaf's value (0 at question nodes)
    bin: np.ndarray           # position of threshold among its feature's sorted thresholds
    root: np.ndarray          # first node of each tree


@njit(cache=True)
def walk(nodes, x, node, f, value):
    """Go from `node` down to a leaf, pretending x[f] == value. Use f = -1 to pretend nothing."""
    while nodes.left[node] != -1:
        g = nodes.feature[node]
        v = value if g == f else x[g]
        if v != v:  # NaN
            go_left = nodes.default_left[node]
        else:
            go_left = v < nodes.threshold[node]
        node = nodes.left[node] if go_left else nodes.right[node]
    return nodes.leaf[node]


@njit(cache=True)
def predict_trees(nodes, X, trees, f, value):
    """Sum of the given trees' leaves for every row, with column f set to `value`."""
    out = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        for t in trees:
            out[i] += walk(nodes, X[i], nodes.root[t], f, value)
    return out


@dataclass
class Forest:
    nodes: Nodes
    base: float
    n_features: int
    thresholds: dict[int, np.ndarray]  # feature -> its sorted distinct thresholds
    is_classifier: bool = False

    @property
    def n_trees(self) -> int:
        return len(self.nodes.root)

    @property
    def all_trees(self) -> np.ndarray:
        return np.arange(self.n_trees)

    def prepare(self, X) -> np.ndarray:
        """XGBoost compares in float32, so round the data the same way it does."""
        return np.ascontiguousarray(X, dtype=np.float32).astype(np.float64)

    def predict(self, X) -> np.ndarray:
        """Raw predictions (before the sigmoid, for a classifier)."""
        return self.base + predict_trees(self.nodes, self.prepare(X), self.all_trees, -1, 0.0)

    def bin_weights(self, X, f) -> np.ndarray:
        """Share of rows whose f value falls in each interval between thresholds.
        The last entry is the share of missing values."""
        ths = self.thresholds[f]
        col = X[:, f]
        bins = np.where(np.isnan(col), len(ths) + 1, np.searchsorted(ths, col, side="right"))
        return np.bincount(bins, minlength=len(ths) + 2) / len(col)

    @classmethod
    def from_arrays(cls, trees, base, n_features, is_classifier=False) -> "Forest":
        """`trees` is a list of (feature, threshold, left, right, default_left, leaf) arrays."""
        sizes = [len(t[0]) for t in trees]
        root = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
        feature, threshold, left, right, default_left, leaf = (
            np.concatenate([np.asarray(t[k]) for t in trees]) for k in range(6)
        )
        shift = np.repeat(root, sizes)
        is_split = left != -1
        thresholds = {
            int(f): np.unique(threshold[is_split & (feature == f)])
            for f in np.unique(feature[is_split])
        }
        node_bin = np.zeros(len(feature), dtype=np.int64)
        for f, ths in thresholds.items():
            mask = is_split & (feature == f)
            node_bin[mask] = np.searchsorted(ths, threshold[mask])
        nodes = Nodes(
            feature=feature.astype(np.int64),
            threshold=threshold.astype(np.float64),
            left=np.where(is_split, left + shift, -1).astype(np.int64),
            right=np.where(is_split, right + shift, -1).astype(np.int64),
            default_left=default_left.astype(np.bool_),
            leaf=np.where(is_split, 0.0, leaf).astype(np.float64),
            bin=node_bin,
            root=root,
        )
        return cls(nodes, float(base), n_features, thresholds, is_classifier)

    @classmethod
    def from_xgboost(cls, model) -> "Forest":
        """Unpack a fitted XGBRegressor (squared error) or binary XGBClassifier."""
        booster = model.get_booster() if hasattr(model, "get_booster") else model
        best = booster.attr("best_iteration")
        if best is not None:  # early stopping: predict() ignores the later trees
            booster = booster[: int(best) + 1]
        learner = json.loads(booster.save_raw("json"))["learner"]

        objective = learner["objective"]["name"]
        if objective not in ("reg:squarederror", "binary:logistic"):
            raise NotImplementedError(f"Objective {objective!r} is not supported.")
        if learner["gradient_booster"]["name"] != "gbtree":
            raise NotImplementedError("Only the gbtree booster is supported.")

        trees = []
        for t in learner["gradient_booster"]["model"]["trees"]:
            if any(t["split_type"]):
                raise NotImplementedError("Categorical splits are not supported.")
            # XGBoost stores a leaf's value in the same slot as a split's threshold
            split_or_leaf = np.array(t["split_conditions"], dtype=np.float32).astype(np.float64)
            trees.append((
                np.array(t["split_indices"]), split_or_leaf,
                np.array(t["left_children"]), np.array(t["right_children"]),
                np.array(t["default_left"]), split_or_leaf,
            ))

        params = learner["learner_model_param"]
        base = float(params["base_score"].strip("[]"))
        is_classifier = objective == "binary:logistic"
        if is_classifier:  # stored as a probability; we work before the sigmoid
            base = np.log(base / (1.0 - base))
        return cls.from_arrays(trees, base, int(params["num_feature"]), is_classifier)
