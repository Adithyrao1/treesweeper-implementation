"""Compare this code with the authors' TreeSweeper package on the same model and data.

    pip install treelite scikit-learn
    git clone https://github.com/ron-wettenstein/TreeSweeper
    python crosscheck.py --authors TreeSweeper            # all four checks
    python crosscheck.py --authors TreeSweeper --full-only  # just the full dataset

Prints the largest difference between the two sets of importances, and the time each took.
"""
import argparse
import sys
import time

import numpy as np
import xgboost as xgb
from sklearn.datasets import fetch_california_housing

parser = argparse.ArgumentParser()
parser.add_argument("--authors", help="folder of the cloned TreeSweeper repo, if it is not pip installed")
parser.add_argument("--full-only", action="store_true", help="only run the full dataset")
args = parser.parse_args()
if args.authors:
    sys.path.insert(0, args.authors)

from treesweeper import FastEFPI, MSE, MAE, R2, LogLoss, Accuracy  # the authors' package
from epfi import Forest, v1_epfi, v2_epfi                           # this repo

THEIRS = {"mse": MSE, "mae": MAE, "r2": R2, "logloss": LogLoss, "accuracy": Accuracy}


def theirs(model, X, y, metric, engine):
    start = time.perf_counter()
    result = FastEFPI(model, approach=engine).permutation_importance(X, y, metric=THEIRS[metric]())
    return np.array([result[f] for f in range(X.shape[1])]), time.perf_counter() - start


def ours(method, forest, X, y, metric):
    start = time.perf_counter()
    result = method(forest, X, y, metric)
    return np.asarray(result), time.perf_counter() - start


def check(title, model, X, y, metrics):
    forest = Forest.from_xgboost(model)
    print(f"\n{title} ({len(X):,} rows, {forest.n_trees} trees)")
    print(f"{'metric':<10}{'largest difference':>20}   seconds: v1, v2, authors fast, authors path_sweep")
    for metric in metrics:
        fast, t_fast = theirs(model, X, y, metric, "fast")
        path, t_path = theirs(model, X, y, metric, "path_sweep")
        v1, t_v1 = ours(v1_epfi, forest, X, y, metric)
        v2, t_v2 = ours(v2_epfi, forest, X, y, metric)
        diff = max(np.abs(mine - other).max() for mine in (v1, v2) for other in (fast, path))
        print(f"{metric:<10}{diff:>20.1e}   {t_v1:.2f}, {t_v2:.2f}, {t_fast:.2f}, {t_path:.2f}", flush=True)


X_all, y_all = fetch_california_housing(return_X_y=True)
rows = np.random.default_rng(0).permutation(len(X_all))[:2000]
model = xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=0, n_jobs=1).fit(X_all, y_all)

if not args.full_only:
    check("Regression", model, X_all[rows], y_all[rows], ["mse", "mae", "r2"])

    X_missing = X_all[rows].copy()
    X_missing[np.random.default_rng(1).random(X_missing.shape) < 0.1] = np.nan
    model_missing = xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=0, n_jobs=1)
    model_missing.fit(X_missing, y_all[rows])
    check("Regression, 10% missing values", model_missing, X_missing, y_all[rows], ["mse", "r2"])

    above_median = (y_all > np.median(y_all)).astype(int)
    classifier = xgb.XGBClassifier(n_estimators=100, max_depth=6, random_state=0, n_jobs=1)
    classifier.fit(X_all, above_median)
    check("Binary classification", classifier, X_all[rows], above_median[rows], ["logloss", "accuracy"])

check("Full dataset", model, X_all, y_all, ["r2"])
