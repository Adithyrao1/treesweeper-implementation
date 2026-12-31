"""Algorithms 2 and 3: the left-to-right sweep, all rows at once. O(n * T * K * D)

Start with the feature below all its thresholds, then cross the thresholds one by one.
Each crossing only re-runs the trees that contain that threshold.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

from epfi.forest import Forest, predict_trees
from epfi.metrics import evaluate, make_metric


def sweep(forest: Forest, X: np.ndarray) -> Iterator[tuple[int, int, np.ndarray]]:
    """Algorithm 2. Yields (feature, interval, predictions for all rows). Intervals are
    0..s from left to right, then s+1 for a missing value."""
    nodes = forest.nodes
    tree_of_node = np.searchsorted(nodes.root, np.arange(len(nodes.feature)), side="right") - 1
    is_split = nodes.left != -1

    original = forest.base + predict_trees(nodes, X, forest.all_trees, -1, 0.0)
    for f, thresholds in forest.thresholds.items():
        f_nodes = np.flatnonzero(is_split & (nodes.feature == f))
        trees_f = np.unique(tree_of_node[f_nodes])
        without_f = original - predict_trees(nodes, X, trees_f, -1, 0.0)

        # Step 1, seed: every question about f is answered "yes, go left"
        prev = np.nextafter(thresholds[0], -np.inf)
        run = without_f + predict_trees(nodes, X, trees_f, f, prev)
        yield f, 0, run

        # Step 2, telescope: cross one threshold at a time
        for i, th in enumerate(thresholds):
            trees_fi = np.unique(tree_of_node[f_nodes[nodes.bin[f_nodes] == i]])
            new = predict_trees(nodes, X, trees_fi, f, th)  # x < th, so th itself goes right
            old = predict_trees(nodes, X, trees_fi, f, prev)
            run = run + new - old
            prev = th
            yield f, i + 1, run

        # Step 3: the missing-value case
        yield f, len(thresholds) + 1, without_f + predict_trees(nodes, X, trees_f, f, np.nan)


def v1_epfi(forest: Forest, X, y, metric: str) -> np.ndarray:
    """Algorithm 3. Score every interval, weighted by the share of rows that fall in it."""
    X, y = forest.prepare(X), np.asarray(y, dtype=np.float64)
    m = make_metric(metric, y)
    base_score = evaluate(m, y, forest.predict(X))
    weights = {f: forest.bin_weights(X, f) for f in forest.thresholds}

    expected = np.zeros(forest.n_features)
    for f, interval, margins in sweep(forest, X):
        expected[f] += weights[f][interval] * evaluate(m, y, margins)

    importance = np.zeros(forest.n_features)
    for f in forest.thresholds:
        importance[f] = m.sign * (expected[f] - base_score)
    return importance
