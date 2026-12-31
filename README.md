# TreeSweeper from scratch

Permutation importance shuffles one feature and measures how much worse the model gets.
One shuffle is noisy, so people average a few. The **expected** permutation feature
importance (EPFI) is the average over *every possible* shuffle, with no noise at all.

This repo is my implementation of three ways to compute it exactly for XGBoost models.
The algorithms and ideas are from the paper
[TreeSweeper: Expected Permutation Feature Importance for Decision Tree Ensembles](https://arxiv.org/abs/2612.14985)
by Ron Wettenstein, Alexander Nadel and Udi Boker. All credit goes to them.

| Version | File | Idea | Time |
|---|---|---|---|
| Naive (Algorithm 1) | [`epfi/naive.py`](epfi/naive.py) | Try all `n` values of the feature, re-running the whole model each time | O(n²FTD) |
| v1 (Algorithms 2 and 3) | [`epfi/v1.py`](epfi/v1.py) | Move the feature from low to high and re-run only the trees that change | O(nTKD) |
| v2 (Section 3.1) | [`epfi/v2.py`](epfi/v2.py) | The same, row by row, skipping questions the row never reaches | O(nTKD) worst case, usually far less |

`n` rows, `F` features, `T` trees, `K` questions per tree, `D` depth.

## Results

![Benchmark](results/benchmark.png)

California Housing, XGBoost with 100 trees of depth 6, scored with R², one CPU core of an
Intel i5-1345U laptop.

| Rows | Naive | v1 | v2 | scikit-learn, 5 shuffles (approximate) |
|---|---|---|---|---|
| 500 | 46.5 s | 1.26 s | 0.13 s | 0.37 s |
| 1,000 | 164 s | 2.35 s | 0.31 s | 0.51 s |
| 2,000 | 643 s | 4.29 s | 0.59 s | 0.70 s |
| 5,000 | 57 min (estimated) | 9.66 s | 1.35 s | 1.31 s |
| 20,640 | 19.7 h (estimated) | 33.7 s | 6.10 s | 4.70 s |

- At 2,000 rows, v2 is about 1,090× faster than naive and v1 is about 150× faster.
- v2 is about 5 to 10× faster than v1.
- On the full dataset scikit-learn is slightly faster than v2, but it is an estimate from five
  shuffles. This dataset has only 8 features, and scikit-learn's cost grows with that number.
- Laptop timings vary: another run was about twice as fast for every method. Trust the
  ratios more than the seconds.
- Naive is estimated above 2,000 rows as rows × features × the time of one full prediction and score.

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                # check correctness
python benchmark.py --quick     # 500 and 1,000 rows
python benchmark.py             # full benchmark, 10 to 25 minutes on a laptop
```

On your own model:

```python
from epfi import Forest, v2_epfi

forest = Forest.from_xgboost(model)          # a fitted XGBRegressor or XGBClassifier
importance = v2_epfi(forest, X, y, "r2")     # or mse, mae, logloss, accuracy
```

## How we know it is right

- Averaging over all 720 shuffles of 6 rows gives the same answer.
- Naive, v1 and v2 agree to within 1e-10, with and without missing values.
- The worked example in Figure 3 of the paper gives 0.9, 2.8, 4.8, 7.8.
- scikit-learn with 200 shuffles agrees within its sampling error.
- The authors' own package gives the same answers (next section).

## Checked against the authors' package

I ran their package and this code on the same XGBoost models and compared the importances.
They agree to about 8 decimal places.

| Test | Rows | Largest difference |
|---|---|---|
| Regression (MSE, MAE, R²) | 2,000 | 1.5e-8 |
| Regression, 10% missing values | 2,000 | 6.1e-9 |
| Binary classification (log loss, accuracy) | 2,000 | 5.1e-10 |
| Full California Housing (R²) | 20,640 | 1.1e-8 |

The biggest importance in each test is between 0.3 and 2.8. The difference shown is the
largest over v1 and v2 against both of their engines (`fast` and `path_sweep`). I did not trace where the small
differences come from.

Speed: about the same as their `path_sweep` engine. Their `fast` engine is much slower than
both v1 and v2. Laptop timings changed by more than 2× between runs, so I don't list seconds.

To repeat it:

```bash
pip install treelite
git clone https://github.com/ron-wettenstein/TreeSweeper
python crosscheck.py --authors TreeSweeper
```

## What is different from the authors' code

- All three versions share one Numba-compiled tree walk, so the comparison is mostly about
  the algorithms. In the authors' package, v1 and v2 use different prediction engines.
  v2's outer loops are compiled here too, while naive and v1 loop over values and
  thresholds in Python.
- v2 finds the next threshold that matters during the walk itself, instead of keeping a
  list of pending questions.

## Limits

XGBoost with squared error or binary logistic loss, numerical features only. For real work,
use the authors' package: [ron-wettenstein/TreeSweeper](https://github.com/ron-wettenstein/TreeSweeper).
Like all permutation importance, the results can mislead when features are strongly correlated.

## Credit

All credit for the algorithms goes to the authors of the paper: Ron Wettenstein, Alexander Nadel
and Udi Boker ([paper](https://arxiv.org/abs/2612.14985),
[their package](https://github.com/ron-wettenstein/TreeSweeper)). I did not come up with any of
the methods. This repo is only my own implementation, written to learn and test their
algorithms, and it is not affiliated with or endorsed by the authors.
