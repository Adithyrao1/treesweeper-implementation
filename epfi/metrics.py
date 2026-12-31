"""Separable metrics (Definition 1 in the paper):

    metric = alpha(y) + beta(y) * sum_i g(y_i, prediction_i)

Only g depends on the prediction, so each metric is just (alpha, beta, g, direction).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

SQUARED, ABSOLUTE, LOGLOSS, CORRECT = range(4)


class Metric(NamedTuple):
    alpha: float
    beta: float
    g: int
    sign: int   # -1 if greater is better, so a useful feature always scores > 0


@njit(cache=True)
def g_value(g, y, margin):
    """The per-row term. For classifiers `margin` is the score before the sigmoid."""
    if g == SQUARED:
        return (y - margin) ** 2
    if g == ABSOLUTE:
        return abs(y - margin)
    if g == LOGLOSS:  # stable form of -y*log(p) - (1-y)*log(1-p)
        return np.logaddexp(0.0, margin) - y * margin
    return 1.0 if (margin >= 0.0) == (y == 1.0) else 0.0


@njit(cache=True)
def g_sum(g, y, margins):
    total = 0.0
    for i in range(len(y)):
        total += g_value(g, y[i], margins[i])
    return total


def make_metric(name: str, y: np.ndarray) -> Metric:
    n = len(y)
    if name == "mse":
        return Metric(0.0, 1.0 / n, SQUARED, 1)
    if name == "mae":
        return Metric(0.0, 1.0 / n, ABSOLUTE, 1)
    if name == "r2":
        return Metric(1.0, -1.0 / np.sum((y - y.mean()) ** 2), SQUARED, -1)
    if name == "logloss":
        return Metric(0.0, 1.0 / n, LOGLOSS, 1)
    if name == "accuracy":
        return Metric(0.0, 1.0 / n, CORRECT, -1)
    raise ValueError(f"Unknown metric {name!r}")


def evaluate(metric: Metric, y: np.ndarray, margins: np.ndarray) -> float:
    return metric.alpha + metric.beta * g_sum(metric.g, y, margins)
