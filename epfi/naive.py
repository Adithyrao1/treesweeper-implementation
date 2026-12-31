"""Algorithm 1: naive exact EPFI. O(n^2 * F * T * D)

For each feature, set the whole column to each of its n values in turn, re-run the
full model, and average the n scores.
"""
import numpy as np

from epfi.forest import Forest, predict_trees
from epfi.metrics import evaluate, make_metric


def naive_epfi(forest: Forest, X, y, metric: str) -> np.ndarray:
    X, y = forest.prepare(X), np.asarray(y, dtype=np.float64)
    m = make_metric(metric, y)
    n = len(X)
    base_score = evaluate(m, y, forest.predict(X))

    importance = np.zeros(forest.n_features)
    for f in forest.thresholds:  # features the model never uses stay at 0
        expected = 0.0
        for j in range(n):
            margins = forest.base + predict_trees(forest.nodes, X, forest.all_trees, f, X[j, f])
            expected += evaluate(m, y, margins) / n
        importance[f] = m.sign * (expected - base_score)
    return importance
