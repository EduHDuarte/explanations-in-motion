"""Training points at which the explanations are computed."""

import math

import numpy as np

DENSE_FRACTION = 0.05
N_SPACED = 100


def saved_points(budget: int, min_point: int, start: int) -> np.ndarray:
    """Every point from start to 5 % of the budget (the fall of the loss),
    then about 100 evenly spaced points to the budget, plus the point of least
    holdout loss of the run, so that the minimum reference is a saved point.
    start is 0 for the MLP (the untrained model) and 1 for XGBoost."""
    dense_end = max(start, math.ceil(DENSE_FRACTION * budget))
    dense = np.arange(start, dense_end + 1)
    spaced = np.linspace(dense_end, budget, N_SPACED + 1).round()
    return np.unique(np.r_[dense, spaced, [min_point, budget]]).astype(np.int64)
