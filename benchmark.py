"""Compare naive, v1, v2 and scikit-learn on California Housing (20,640 rows, 8 features).

    python benchmark.py            # a few minutes; downloads the dataset once
    python benchmark.py --quick    # 500 and 1,000 rows only

Everything runs on one CPU core. The model is trained once on the full dataset, then
each method explains it on growing samples of the rows, scored with R2.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.datasets import fetch_california_housing
from sklearn.inspection import permutation_importance

from epfi import Forest, naive_epfi, v1_epfi, v2_epfi
from epfi.metrics import evaluate, make_metric

RESULTS = Path(__file__).parent / "results"
NAIVE_MAX_ROWS = 2000  # above this, naive is estimated instead of run


def timed(function, repeats):
    """Median time over `repeats` runs, and the last result."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), result


def estimate_naive(forest, X, y):
    """The paper's estimate (Appendix B): n * F * (one prediction + one metric)."""
    m = make_metric("r2", y)
    seconds, _ = timed(lambda: evaluate(m, y, forest.predict(X)), 5)
    return seconds * len(X) * len(forest.thresholds)


def plot(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#191919", "#666666"
    series = [("naive", "Naive (exact)", "#257de0"), ("v1", "v1 (exact)", "#f47230"),
              ("sklearn_5_repeats", "scikit-learn, 5 shuffles (approximate)", "#f2a600"),
              ("v2", "v2 (exact)", "#00b894")]
    final = table[table.rows == table.rows.max()].set_index("method").seconds
    up, down = ("v2", "sklearn_5_repeats") if final["v2"] > final["sklearn_5_repeats"] \
        else ("sklearn_5_repeats", "v2")
    nudge = {up: 6, down: -6}  # these two finish close together, so spread their labels
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=160)
    for method, label, color in series:
        rows = table[table.method == method].sort_values("rows")
        done = rows[~rows.estimated]
        ax.plot(done.rows, done.seconds, color=color, lw=2, marker="o", ms=8,
                mec="white", mew=1.5, label=label)
        guess = rows[rows.estimated]
        if len(guess):
            join = pd.concat([done.tail(1), guess])
            ax.plot(join.rows, join.seconds, color=color, lw=2, ls="--")
            ax.plot(guess.rows, guess.seconds, color=color, ls="", marker="o", ms=8,
                    mfc="white", mew=2)
        last = rows.iloc[-1]
        s = last.seconds
        text = f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.1f} min" if s >= 60 else f"{s:.2g} s"
        ax.annotate(text + (" (estimated)" if last.estimated else ""), (last.rows, s),
                    xytext=(9, nudge.get(method, 0)), textcoords="offset points",
                    va="center", color=ink, fontsize=10)
    ax.set_xscale("log")
    ax.set_yscale("log")
    sizes = sorted(table.rows.unique())
    ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
    ax.minorticks_off()
    ax.set_xlim(sizes[0] * 0.85, sizes[-1] * 2.1)
    ax.set_xlabel("Rows explained", color=muted)
    ax.set_ylabel("Seconds (log scale)", color=muted)
    ax.set_title("Time to compute permutation importance", loc="left", color=ink,
                 fontsize=14, pad=30)
    ax.text(0, 1.03, "California Housing, XGBoost with 100 trees of depth 6, one CPU core",
            transform=ax.transAxes, color=muted, fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=muted, length=0)
    ax.legend(frameon=False, loc="upper left", labelcolor=ink, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="only 500 and 1,000 rows")
    args = parser.parse_args()

    data = fetch_california_housing()
    X_all, y_all = data.data, data.target
    model = xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=0, n_jobs=1)
    model.fit(X_all, y_all)
    forest = Forest.from_xgboost(model)
    order = np.random.default_rng(0).permutation(len(X_all))
    print(f"{forest.n_trees} trees, {np.sum(forest.nodes.left != -1)} questions, "
          f"{sum(map(len, forest.thresholds.values()))} distinct thresholds")

    # Compile the Numba code first so that compiling is not timed
    for method in (naive_epfi, v1_epfi, v2_epfi):
        method(forest, X_all[:20], y_all[:20], "r2")

    records = []
    sizes = [500, 1000] if args.quick else [500, 1000, 2000, 5000, len(X_all)]
    for n in sizes:
        X, y = X_all[order[:n]], y_all[order[:n]]
        exact = {}

        def record(method, seconds, estimated=False):
            records.append(dict(rows=n, method=method, seconds=seconds, estimated=estimated))
            print(f"{n:>7,} rows  {method:<18} {seconds:>12.3f} s{'  (estimated)' * estimated}",
                  flush=True)

        if n <= NAIVE_MAX_ROWS:
            seconds, exact["naive"] = timed(lambda: naive_epfi(forest, X, y, "r2"), 1)
            record("naive", seconds)
        else:
            record("naive", estimate_naive(forest, X, y), estimated=True)
        seconds, exact["v1"] = timed(lambda: v1_epfi(forest, X, y, "r2"), 3)
        record("v1", seconds)
        seconds, exact["v2"] = timed(lambda: v2_epfi(forest, X, y, "r2"), 3)
        record("v2", seconds)
        seconds, approx = timed(lambda: permutation_importance(
            model, X, y, scoring="r2", n_repeats=5, random_state=0, n_jobs=1), 3)
        record("sklearn_5_repeats", seconds)

        gap = max(np.abs(v - exact["v2"]).max() for v in exact.values())
        print(f"{'':>13} largest difference between {', '.join(exact)}: {gap:.1e}")
        assert gap < 1e-9, "the exact algorithms disagree"

    table = pd.DataFrame(records)
    importances = pd.DataFrame({
        "feature": data.feature_names, "v1": exact["v1"], "v2": exact["v2"],
        "sklearn_5_repeats": approx.importances_mean,
        "sklearn_std_between_shuffles": approx.importances_std,
    }).sort_values("v2", ascending=False)
    print("\nImportance (drop in R2) on the largest sample:")
    print(importances.to_string(index=False, float_format="%.4f"))

    if not args.quick:  # a quick run must not overwrite the full results
        RESULTS.mkdir(exist_ok=True)
        table.to_csv(RESULTS / "benchmark.csv", index=False)
        importances.to_csv(RESULTS / "importances.csv", index=False)
        plot(table, RESULTS / "benchmark.png")


if __name__ == "__main__":
    main()
