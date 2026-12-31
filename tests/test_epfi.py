from itertools import permutations

import numpy as np
import pytest
import xgboost as xgb
from sklearn.inspection import permutation_importance

from epfi import Forest, naive_epfi, v1_epfi, v2_epfi
from epfi.metrics import evaluate, make_metric
from epfi.v1 import sweep
from epfi.v2 import walk_interval


def make_data(n=200, classifier=False, nan=False, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    # feature 0 is used several times per path, so nested splits are exercised
    y = np.sin(3 * X[:, 0]) + 0.5 * X[:, 1] ** 2 - X[:, 2] * (X[:, 0] > 0)
    if classifier:
        y = (y + rng.normal(scale=0.5, size=n) > 0.3).astype(float)
    if nan:
        X[rng.uniform(size=X.shape) < 0.15] = np.nan
    return X, y


def fit(X, y, classifier=False):
    cls = xgb.XGBClassifier if classifier else xgb.XGBRegressor
    return cls(n_estimators=15, max_depth=5, learning_rate=0.3, n_jobs=1).fit(X, y)


def tree(root):
    """Nested tuples (feature, threshold, left, right) with numbers as leaves."""
    rows = []

    def add(node):
        i = len(rows)
        rows.append(None)
        if isinstance(node, tuple):
            f, th, left, right = node
            l, r = add(left), add(right)
            rows[i] = (f, th, l, r, True, 0.0)
        else:
            rows[i] = (0, 0.0, -1, -1, False, node)
        return i

    add(root)
    return [np.array(col) for col in zip(*rows)]


LONGITUDE, LATITUDE, MEDINC, AVEROOMS = range(4)


def paper_forest():
    """The three trees of Figure 3."""
    return Forest.from_arrays([
        tree((LONGITUDE, -118.0, (LATITUDE, 34.5, -0.9, 0.1), (LATITUDE, 34.5, -0.2, 0.5))),
        tree((MEDINC, 3.0, (MEDINC, 1.0, 0.3, 2.0), (AVEROOMS, 3.0, 1.0, 3.0))),
        tree((AVEROOMS, 2.0, (MEDINC, 3.0, -0.3, 0.1), (AVEROOMS, 5.0, 2.0, 5.0))),
    ], base=0.0, n_features=4)


@pytest.mark.parametrize("medinc, expected", [
    (4.0, [0.9, 2.8, 4.8, 7.8]),  # the house in Figure 3
    (2.0, [1.5, 3.8, 3.8, 6.8]),  # this house never reaches "AveRooms < 3"
])
def test_sweep_on_paper_example(medinc, expected):
    house = np.array([[-115.0, 33.0, medinc, 3.0]])
    got = [m[0] for f, i, m in sweep(paper_forest(), house) if f == AVEROOMS and i <= 3]
    np.testing.assert_allclose(got, expected)


def test_v2_skips_unreachable_threshold():
    forest = paper_forest()
    house = np.array([-115.0, 33.0, 2.0, 3.0])
    leaf, next_change = walk_interval(forest.nodes, house, forest.nodes.root[1], AVEROOMS, 0)
    assert (leaf, next_change) == (2.0, -1)  # Tree 2 can never change


@pytest.mark.parametrize("classifier", [False, True])
@pytest.mark.parametrize("nan", [False, True])
def test_predictions_match_xgboost(classifier, nan):
    X, y = make_data(classifier=classifier, nan=nan)
    model = fit(X, y, classifier)
    np.testing.assert_allclose(
        Forest.from_xgboost(model).predict(X), model.predict(X, output_margin=True), atol=1e-5)


@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("metric", ["mse", "mae", "r2", "logloss", "accuracy"])
def test_three_algorithms_agree(metric, nan):
    classifier = metric in ("logloss", "accuracy")
    X, y = make_data(classifier=classifier, nan=nan)
    forest = Forest.from_xgboost(fit(X, y, classifier))
    naive = naive_epfi(forest, X, y, metric)
    assert np.abs(naive).max() > 0.01
    np.testing.assert_allclose(v1_epfi(forest, X, y, metric), naive, atol=1e-10)
    np.testing.assert_allclose(v2_epfi(forest, X, y, metric), naive, atol=1e-10)


@pytest.mark.parametrize("metric", ["r2", "accuracy"])
def test_equals_average_over_every_permutation(metric):
    """The definition itself: average PFI over all 6! = 720 shuffles."""
    classifier = metric == "accuracy"
    X, y = make_data(classifier=classifier)
    forest = Forest.from_xgboost(fit(X, y, classifier))
    X, y = X[:6], y[:6]
    m = make_metric(metric, y)
    base = evaluate(m, y, forest.predict(X))
    expected = np.zeros(5)
    for f in range(5):
        scores = []
        for p in permutations(range(6)):
            shuffled = X.copy()
            shuffled[:, f] = X[list(p), f]
            scores.append(evaluate(m, y, forest.predict(shuffled)))
        expected[f] = m.sign * (np.mean(scores) - base)
    np.testing.assert_allclose(v2_epfi(forest, X, y, metric), expected, atol=1e-10)


def test_close_to_sklearn():
    X, y = make_data()
    model = fit(X, y)
    r = permutation_importance(model, X, y, scoring="r2", n_repeats=200, random_state=0)
    error = 5 * r.importances_std / np.sqrt(200) + 1e-6
    assert np.all(np.abs(v2_epfi(Forest.from_xgboost(model), X, y, "r2") - r.importances_mean) < error)


def test_unsupported_objective_is_rejected():
    X, _ = make_data()
    model = xgb.XGBClassifier(n_estimators=2).fit(X, np.arange(len(X)) % 3)
    with pytest.raises(NotImplementedError):
        Forest.from_xgboost(model)
