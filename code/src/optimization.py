"""Ranking and weighted sparse maximum coverage with spacing constraints."""
import numpy as np


def weighted_score(features, weights):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (4,) or not np.isfinite(weights).all() or (
        (weights < 0).any() or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError("Expected four nonnegative weights summing to one")
    return features @ weights


def row_indices(matrix, row):
    return matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]


def ranked_selection(scores, conflicts, k):
    available = np.ones(len(scores), dtype=bool)
    selected = []
    for row in np.argsort(-scores, kind="stable"):
        if len(selected) == k:
            break
        if available[row]:
            selected.append(int(row))
            available[row] = False
            available[row_indices(conflicts, row)] = False
    return selected, "budget_reached" if len(selected) == k else "no_eligible_candidates"


def greedy_selection(coverage, weights, baseline, conflicts, k, suitability=None, alpha=0):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    factor = 1 if alpha == 0 else (1 - alpha) + alpha * np.asarray(suitability)
    remaining = np.where(baseline, 0., weights)
    available = np.ones(coverage.shape[0], dtype=bool)
    selected = []
    for _ in range(k):
        if not available.any():
            return selected, "no_eligible_candidates"
        marginal = coverage @ remaining
        eligible = available & (marginal > 0)
        if not eligible.any():
            return selected, "no_positive_marginal_gain"
        row = int(np.argmax(np.where(eligible, marginal * factor, -np.inf)))
        selected.append(row)
        remaining[row_indices(coverage, row)] = 0
        available[row] = False
        available[row_indices(conflicts, row)] = False
    return selected, "budget_reached"
