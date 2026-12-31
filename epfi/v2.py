"""Section 3.1 of the paper: the same sweep, one row at a time, skipping questions the
row can never reach. O(n * T * K * D) worst case, usually far less.

The paper describes v2 in words only. This version answers "which threshold matters
next?" during the walk itself: whenever the walk goes left at a question about f, that
question would flip once f reached its threshold, so the smallest such threshold is
where the leaf changes next. Everything in between is skipped.
"""
import numpy as np
from numba import njit

from epfi.forest import Forest, walk
from epfi.metrics import g_value, make_metric


@njit(cache=True)
def walk_interval(nodes, x, node, f, interval):
    """Walk to a leaf with f inside `interval`. Also return the bin of the next
    threshold that would change this walk (-1 if none)."""
    next_change = -1
    while nodes.left[node] != -1:
        g = nodes.feature[node]
        if g == f:
            b = nodes.bin[node]
            go_left = interval <= b
            if go_left and (next_change == -1 or b < next_change):
                next_change = b
        elif x[g] != x[g]:  # NaN
            go_left = nodes.default_left[node]
        else:
            go_left = x[g] < nodes.threshold[node]
        node = nodes.left[node] if go_left else nodes.right[node]
    return nodes.leaf[node], next_change


@njit(cache=True)
def _sweep_rows(nodes, X, y, base, offset, weights, g):
    """Per feature: sum over rows of (expected g after shuffling f) - (g now)."""
    n_features = len(offset) - 1
    change = np.zeros(offset[-1])                 # leaf changes at each interval's start
    gain = np.zeros(n_features)
    entry = np.full(n_features, -1)               # first f question on this row's path
    path = np.empty(n_features, np.int64)         # features met in the current tree
    used = np.zeros(n_features, np.bool_)         # features met in any tree by this row

    for i in range(len(X)):
        x = X[i]
        margin = base
        for root in nodes.root:
            # 1. Normal prediction, noting the first question about each feature
            node, n_path = root, 0
            while nodes.left[node] != -1:
                f = nodes.feature[node]
                if entry[f] == -1:
                    entry[f] = node
                    path[n_path] = f
                    n_path += 1
                if x[f] != x[f]:
                    go_left = nodes.default_left[node]
                else:
                    go_left = x[f] < nodes.threshold[node]
                node = nodes.left[node] if go_left else nodes.right[node]
            actual = nodes.leaf[node]
            margin += actual

            # 2. Sweep only the features on that path; no other feature can matter here
            for k in range(n_path):
                f = path[k]
                start, first = entry[f], offset[f]
                interval, previous = 0, actual
                while True:
                    leaf, next_change = walk_interval(nodes, x, start, f, interval)
                    change[first + interval] += leaf - previous
                    previous = leaf
                    if next_change == -1:
                        break
                    interval = next_change + 1
                # last slot: f is missing
                change[offset[f + 1] - 1] += walk(nodes, x, start, f, np.nan) - actual
                entry[f] = -1
                used[f] = True

        # 3. Add up the changes left to right and score each interval (Algorithm 3)
        g_now = g_value(g, y[i], margin)
        for f in range(n_features):
            if not used[f]:
                continue
            used[f] = False
            nan_slot = offset[f + 1] - 1
            run, g_run, expected = margin, g_now, 0.0
            for b in range(offset[f], nan_slot):
                if change[b] != 0.0:
                    run += change[b]
                    g_run = g_value(g, y[i], run)
                    change[b] = 0.0
                expected += weights[b] * g_run
            if weights[nan_slot] > 0.0:
                expected += weights[nan_slot] * g_value(g, y[i], margin + change[nan_slot])
            change[nan_slot] = 0.0
            gain[f] += expected - g_now
    return gain


def v2_epfi(forest: Forest, X, y, metric: str) -> np.ndarray:
    X, y = forest.prepare(X), np.asarray(y, dtype=np.float64)
    m = make_metric(metric, y)

    # Feature f owns the slots offset[f]:offset[f + 1], one per interval + one for NaN
    sizes = [len(forest.thresholds[f]) + 2 if f in forest.thresholds else 0
             for f in range(forest.n_features)]
    offset = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    weights = np.zeros(offset[-1])
    for f in forest.thresholds:
        weights[offset[f]:offset[f + 1]] = forest.bin_weights(X, f)

    gain = _sweep_rows(forest.nodes, X, y, forest.base, offset, weights, m.g)
    return m.sign * m.beta * gain  # alpha cancels: it is in both scores
