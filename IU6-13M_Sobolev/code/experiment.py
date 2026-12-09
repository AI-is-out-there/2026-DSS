"""Compare two alarm rules on the same simulated server-room snapshots."""
from collections import Counter
from random import Random


def neighbours(node):
    row, col = divmod(node, 8)
    return [8 * r + c for r, c in ((row-1, col), (row+1, col),
                                    (row, col-1), (row, col+1))
            if 0 <= r < 3 and 0 <= c < 8]


def run():
    rng = Random(2026)
    totals = Counter()
    for scenario in ("normal", "bias", "zone", "local"):
        for _ in range(500):
            node = rng.randrange(24)
            adjacent = neighbours(node)
            temp = [rng.gauss(23, 1) for _ in range(24)]
            if scenario != "normal":
                temp[node] += rng.uniform(4, 9)
            if scenario == "zone":
                for other in adjacent:
                    temp[other] += rng.uniform(2, 6)
            threshold = temp[node] > 27
            confirmed = threshold and any(temp[i] > 27 for i in adjacent)
            totals[scenario, "threshold"] += threshold
            totals[scenario, "confirmed"] += confirmed
    for scenario in ("normal", "bias", "zone", "local"):
        print(scenario, totals[scenario, "threshold"], totals[scenario, "confirmed"])


if __name__ == "__main__":
    run()
