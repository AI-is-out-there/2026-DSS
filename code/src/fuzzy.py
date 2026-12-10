"""Four-input Mamdani inference with an exhaustive rule base."""
from itertools import product

import numpy as np

CRITERIA = ("Demand", "Transit", "Cycling", "ParkingGap")
INPUT_TERMS = ("Низкий", "Средний", "Высокий")
OUTPUT_TERMS = ("Очень низкая", "Низкая", "Средняя", "Высокая", "Очень высокая")
INPUT_NODES = (
    (0, 0, .20, .45),
    (.25, .50, .50, .75),
    (.55, .80, 1, 1),
)
OUTPUT_NODES = (
    (0, 0, .10, .25),
    (.10, .25, .25, .40),
    (.30, .50, .50, .70),
    (.60, .75, .75, .90),
    (.75, .90, 1, 1),
)
UNIVERSE = np.linspace(0, 1, 201)


def membership(values, nodes):
    """Trapezoid, including triangular and shoulder cases."""
    a, b, c, d = nodes
    values = np.asarray(values, dtype=float)
    rising = (values - a) / (b - a) if a < b else values >= a
    falling = (d - values) / (d - c) if c < d else values <= d
    return np.clip(np.minimum(rising, falling), 0, 1)


def consequent(demand, transit, cycling, gap):
    """Domain rules in priority order, then an ordinal rule for the rest."""
    if demand == gap == 2:
        return 4
    if demand == transit == cycling == 2:
        return 3
    if demand == transit == 0:
        return 0
    if demand == gap == 0:
        return 1
    if demand == 1 and gap == 2:
        return 3
    if demand == 2 and cycling == 0:
        return 2
    return (35*demand + 20*transit + 15*cycling + 30*gap + 25) // 50


RULES = tuple((terms, consequent(*terms)) for terms in product(range(3), repeat=4))
OUTPUT_MEMBERSHIP = np.stack([membership(UNIVERSE, nodes) for nodes in OUTPUT_NODES])
# Trapezoidal quadrature on a uniform grid; the common step cancels in the ratio.
INTEGRATION_WEIGHTS = np.ones(UNIVERSE.size)
INTEGRATION_WEIGHTS[[0, -1]] = .5


def aggregated_membership(features):
    features = np.asarray(features, dtype=float)
    inputs = np.stack([membership(features, nodes) for nodes in INPUT_NODES], axis=-1)
    strength = np.zeros((len(features), len(OUTPUT_TERMS)))
    for terms, output in RULES:
        activation = inputs[:, np.arange(4), terms].min(axis=1)
        np.maximum(strength[:, output], activation, out=strength[:, output])
    aggregated = np.zeros((len(features), UNIVERSE.size))
    for k, shape in enumerate(OUTPUT_MEMBERSHIP):
        np.maximum(aggregated, np.minimum(strength[:, k, None], shape), out=aggregated)
    return aggregated


def mamdani(features, batch_size=2048):
    """Defuzzify by centroid, bounding the intermediate array size."""
    features = np.asarray(features, dtype=float)
    if (features.ndim != 2 or features.shape[1] != len(CRITERIA)
            or not np.isfinite(features).all()
            or np.any((features < 0) | (features > 1))):
        raise ValueError("Mamdani expects four finite criteria in [0, 1]")
    scores = np.empty(len(features))
    for start in range(0, len(features), batch_size):
        batch = slice(start, start + batch_size)
        mass = aggregated_membership(features[batch]) * INTEGRATION_WEIGHTS
        scores[batch] = (mass * UNIVERSE).sum(axis=1) / mass.sum(axis=1)
    return scores
