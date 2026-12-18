"""The four measures that compare an explanation vector with a reference.

Each measure takes (a, ref): the vector at a training point and the reference
it is compared with. The references are the previous saved point, the final
one and the saved point of least holdout loss. The vector compared is the
global one: the mean |phi| over the explained rows for a local method, and the
method's own vector for a global one (permutation, whose sign is kept).
"""

import math
from collections.abc import Callable
from functools import partial

import numpy as np
from scipy.stats import spearmanr


def spearman(a: np.ndarray, ref: np.ndarray) -> float:
    """Spearman rank correlation, ties at their mean rank
    (scipy.stats.spearmanr); NaN for a constant vector."""
    if np.ptp(a) == 0 or np.ptp(ref) == 0:
        return float("nan")
    return float(spearmanr(a, ref).statistic)


def cosine(a: np.ndarray, ref: np.ndarray) -> float:
    """Cosine similarity; NaN for a zero vector."""
    na, nr = np.linalg.norm(a), np.linalg.norm(ref)
    return float("nan") if na == 0 or nr == 0 else float(a @ ref / (na * nr))


def relative_l2(a: np.ndarray, ref: np.ndarray) -> float:
    """||a - ref|| / ||ref||, with the reference norm in the denominator, so it
    sees a change of scale; NaN for a zero reference."""
    nr = np.linalg.norm(ref)
    return float("nan") if nr == 0 else float(np.linalg.norm(a - ref) / nr)


def jaccard_topk(a: np.ndarray, ref: np.ndarray, k: int) -> float:
    """Jaccard index of the sets of the k largest entries, by signed value, so a
    negative entry (a permutation importance that a shuffle lowered by chance)
    ranks below every non-negative one.

    Ties keep the lower attribute index (stable argsort), so several exact
    zeros, as in an XGBoost model with few trees, fill the top k with the same
    low indices.
    """
    if not 1 <= k <= len(a):
        raise ValueError("need 1 <= k <= number of attributes")
    top_a = set(np.argsort(-a, kind="stable")[:k].tolist())
    top_r = set(np.argsort(-ref, kind="stable")[:k].tolist())
    return len(top_a & top_r) / len(top_a | top_r)


def measures(k: int) -> dict[str, Callable[[np.ndarray, np.ndarray], float]]:
    """The four measures, the Jaccard one at k."""
    return {
        "spearman": spearman,
        "cosine": cosine,
        "relative_l2": relative_l2,
        f"jaccard@{k}": partial(jaccard_topk, k=k),
    }


def jaccard_k(n_attributes: int) -> int:
    """k of the top-k Jaccard: a quarter of the attributes, rounded up, at
    least 2, so that it asks about a like share of every data set."""
    return max(2, math.ceil(0.25 * n_attributes))


REFERENCES = ("previous", "final", "holdout_min")


def global_vectors(explanations: np.ndarray) -> np.ndarray:
    """(points, attributes): the mean |phi| over rows of a local method
    (points, rows, attributes); a global method is returned as it is."""
    if explanations.ndim == 3:
        return np.abs(explanations).mean(axis=1)
    if explanations.ndim == 2:
        return explanations
    raise ValueError("need (points, rows, attributes) or (points, attributes)")
