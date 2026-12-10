"""Evaluation on a fixed set of demand points and stable candidate identifiers."""
import numpy as np
from scipy.spatial import cKDTree

from .optimization import row_indices


def covered_mask(selected, coverage, baseline):
    covered = baseline.copy()
    for row in selected:
        covered[row_indices(coverage, row)] = True
    return covered


def coverage_trace(selected, coverage, weights, baseline):
    """Weighted coverage after each placement, including the state at K=0."""
    remaining = np.where(baseline, 0., weights)
    gains = np.empty(len(selected) + 1)
    gains[0] = weights[baseline].sum()
    for step, row in enumerate(selected, start=1):
        demand_indices = row_indices(coverage, row)
        gains[step] = remaining[demand_indices].sum()
        remaining[demand_indices] = 0
    return gains.cumsum() / weights.sum()


def evaluate(selected, coverage, weights, baseline, demand_xy, parking_xy, candidate_xy,
             features, suitability):
    covered = covered_mask(selected, coverage, baseline)
    new_coverage = covered & ~baseline
    sites = np.vstack([parking_xy, candidate_xy[selected]])
    mean_distance = cKDTree(sites).query(demand_xy)[0].mean()
    return {
        "weighted_coverage": float(weights[covered].sum() / weights.sum()),
        "point_coverage": float(covered.mean()),
        "weighted_gain": float(weights[new_coverage].sum() / weights.sum()),
        "point_gain": float(new_coverage.mean()),
        "mean_distance_m": float(mean_distance),
        "mean_mamdani": float(suitability[selected].mean()) if selected else None,
        "mean_transit": float(features[selected, 1].mean()) if selected else None,
        "mean_cycling": float(features[selected, 2].mean()) if selected else None,
        "actual_K": len(selected),
    }


def jaccard(first_ids, second_ids):
    first, second = set(first_ids), set(second_ids)
    union = first | second
    return len(first & second) / len(union) if union else 1.0


def assess_hypothesis(metrics):
    """Compare coverage and suitability without defining a new composite score."""
    combo = metrics["combined"]
    comparisons = {}
    for method in ("weighted", "mamdani", "greedy"):
        other = metrics[method]
        comparisons[method] = {
            "weighted_coverage_delta_pp": 100 * (combo["weighted_coverage"] - other["weighted_coverage"]),
            "mean_mamdani_delta": (combo["mean_mamdani"] - other["mean_mamdani"]
                                  if combo["actual_K"] and other["actual_K"] else None),
            "mean_distance_delta_m": combo["mean_distance_m"] - other["mean_distance_m"],
            "mean_transit_delta": (combo["mean_transit"] - other["mean_transit"]
                                  if combo["actual_K"] and other["actual_K"] else None),
            "mean_cycling_delta": (combo["mean_cycling"] - other["mean_cycling"]
                                  if combo["actual_K"] and other["actual_K"] else None),
        }
    base = comparisons["weighted"]
    coverage = base["weighted_coverage_delta_pp"]
    suitability = base["mean_mamdani_delta"]
    if suitability is None:
        conclusion = "Сравнение привлекательности невозможно: один из методов не выбрал площадок."
    elif coverage > 0 and suitability > 0:
        conclusion = "Гипотеза поддержана в основном опыте. Охват и средняя привлекательность выше у комбинированного метода, чем у взвешенной суммы."
    elif coverage >= 0 and suitability >= 0 and (coverage > 0 or suitability > 0):
        conclusion = "Гипотеза поддержана в основном опыте. Комбинация улучшила одну метрику при равном значении другой."
    elif coverage * suitability < 0:
        conclusion = "Получен компромисс между охватом и привлекательностью. Вывод о более сбалансированном размещении зависит от приоритета этих метрик."
    else:
        conclusion = "Основной опыт не показал преимущества комбинации перед взвешенной суммой по охвату и привлекательности."
    return {"conclusion": conclusion, "combined_vs": comparisons}
