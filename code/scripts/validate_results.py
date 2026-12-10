"""Verify the CSV protocol and recompute paired GCN effects."""

import argparse
import csv
import math
import statistics
from itertools import product
from pathlib import Path

GRAPH_SEEDS = range(2026, 2031)
SPLIT_INITIALIZATIONS = {42: 101, 43: 138, 44: 175}
RUN_KEYS = ("graph_seed", "split_seed", "init_seed")
COUNTS = ("tn", "fp", "fn", "tp")
METRICS = ("accuracy", "precision", "recall", "macro_f1")
TEST_SIZE = 48
MODELS = ("MLP", "GCN", "GCN-no-edges", "GCN-rewired", "GraphSAGE", "GAT")
PAIR_COLUMNS = ("delta_no_edges", "delta_rewired")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing = set(required) - set(header)
        require(not missing, f"{path}: отсутствуют столбцы {sorted(missing)}")
        require(len(header) == len(set(header)), f"{path}: повтор столбца")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            complete = None not in row and all(
                value is not None and value.strip() for value in row.values()
            )
            require(complete, f"{location}: пустое или лишнее поле")
            yield location, row


def seed_key(row):
    return tuple(int(row[column]) for column in RUN_KEYS)


def expected_pairs():
    return {
        (graph, split, init)
        for graph, (split, init) in product(GRAPH_SEEDS, SPLIT_INITIALIZATIONS.items())
    }


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def count_metrics(tn, fp, fn, tp):
    f1_zero = ratio(2 * tn, 2 * tn + fp + fn)
    f1_one = ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "accuracy": ratio(tn + tp, tn + fp + fn + tp),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "macro_f1": (f1_zero + f1_one) / 2,
    }


def validate_results(path, models, atol):
    results = {}
    for location, row in csv_rows(path, (*RUN_KEYS, "model", *COUNTS, *METRICS, "best_epoch")):
        key = (*seed_key(row), row["model"])
        require(key not in results, f"{location}: повтор ключа {key}")
        counts = tuple(int(row[column]) for column in COUNTS)
        require(min(counts) >= 0 and sum(counts) == TEST_SIZE, f"{location}: матрица {counts}")
        tn, fp, fn, tp = counts
        require(tn + fp == fn + tp == TEST_SIZE // 2, f"{location}: нарушен баланс классов")
        require(1 <= int(row["best_epoch"]) <= 170, f"{location}: неверная эпоха checkpoint")
        calculated_metrics = count_metrics(*counts)
        for name, calculated in calculated_metrics.items():
            value = float(row[name])
            matches = 0 <= value <= 1 and math.isclose(value, calculated, abs_tol=atol, rel_tol=0)
            require(matches, f"{location}: {name}={value}, по матрице {calculated}")
        results[key] = row

    expected = {(*seeds, model) for seeds, model in product(expected_pairs(), models)}
    missing = sorted(expected - results.keys())
    extra = sorted(results.keys() - expected)
    require(not missing and not extra, f"{path}: недостающие ключи {missing}, лишние {extra}")
    return results


def validate_graphs(path):
    seeds = []
    for location, row in csv_rows(path, ("graph_seed", "nodes", "edges", "connected", "class0", "class1")):
        seeds.append(int(row["graph_seed"]))
        require(int(row["nodes"]) == 240, f"{location}: неверное число вершин")
        require(int(row["class0"]) == int(row["class1"]) == 120, f"{location}: нарушен баланс классов")
        require(239 <= int(row["edges"]) <= 240 * 239 // 2, f"{location}: неверное число рёбер")
        require(row["connected"].lower() == "true", f"{location}: граф должен быть связным")
    require(sorted(seeds) == list(GRAPH_SEEDS), f"{path}: ожидаются графы {list(GRAPH_SEEDS)}")


def validate_pairs(path, results, models, columns, atol, scale):
    original, no_edges, shuffled = models[1:4]
    expected = expected_pairs()
    pairs = {}
    for location, row in csv_rows(path, (*RUN_KEYS[:2], *models, *columns)):
        split_seed = int(row["split_seed"])
        require(split_seed in SPLIT_INITIALIZATIONS, f"{location}: неизвестное разбиение {split_seed}")
        init_seed = int(row.get("init_seed", SPLIT_INITIALIZATIONS[split_seed]))
        seeds = (int(row["graph_seed"]), split_seed, init_seed)
        require(seeds in expected, f"{location}: неизвестное сочетание {seeds}")
        require(seeds not in pairs, f"{location}: повтор сочетания {seeds}")
        for model in models:
            score = float(results[(*seeds, model)]["macro_f1"])
            require(math.isclose(float(row[model]), score, abs_tol=atol, rel_tol=0),
                    f"{location}: macro-F1 {model} отличается от results.csv")
        reference = float(results[(*seeds, original)]["macro_f1"])
        differences = tuple(
            reference - float(results[(*seeds, control)]["macro_f1"])
            for control in (no_edges, shuffled)
        )
        for column, difference in zip(columns, differences):
            value = float(row[column])
            matches = math.isclose(value, scale * difference, abs_tol=scale * atol, rel_tol=0)
            require(matches, f"{location}: {column}={value}, по results.csv {scale * difference}")
        pairs[seeds] = differences

    missing = sorted(expected - pairs.keys())
    require(not missing, f"{path}: отсутствуют пары {missing}")
    return pairs


def print_summary(results, models, pairs):
    print(f"Проверено {len(results)} запусков, {len(GRAPH_SEEDS)} графов и {len(pairs)} пар.")
    for model in models:
        values = [float(results[(*seeds, model)]["macro_f1"]) for seeds in sorted(pairs)]
        print(f"{model}: средняя macro-F1 {100 * statistics.mean(values):.1f}%")
    for index, control in enumerate(models[2:4]):
        differences = [pair[index] for pair in pairs.values()]
        positive = sum(value > 0 for value in differences)
        print(
            f"{models[1]} минус {control}: {100 * statistics.mean(differences):+.1f} п. п., "
            f"SD {100 * statistics.stdev(differences):.1f} п. п., "
            f"положительных пар {positive}/{len(pairs)}"
        )
        negative_graphs = [
            graph for graph in GRAPH_SEEDS
            if statistics.mean(pair[index] for seeds, pair in pairs.items() if seeds[0] == graph) < 0
        ]
        print(f"Графы с отрицательным средним эффектом: {negative_graphs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "outputs")
    parser.add_argument(
        "--models", nargs=6, default=MODELS,
        metavar=("MLP", "GCN", "NO_EDGES", "SHUFFLED", "SAGE", "GAT"),
    )
    parser.add_argument(
        "--pair-columns", nargs=2, default=PAIR_COLUMNS,
        metavar=("NO_EDGES_DELTA", "SHUFFLED_DELTA"),
    )
    parser.add_argument("--pair-scale", type=int, choices=(1, 100), default=1)
    parser.add_argument("--atol", type=float, default=1e-8, help="Допуск в долях единицы")
    args = parser.parse_args()
    try:
        require(len(set(args.models)) == 6, "Имена конфигураций должны различаться")
        require(len(set(args.pair_columns)) == 2, "Столбцы разностей должны различаться")
        require(math.isfinite(args.atol) and args.atol >= 0, "Допуск должен быть конечным и неотрицательным")
        results = validate_results(args.experiment / "results.csv", args.models, args.atol)
        validate_graphs(args.experiment / "graphs.csv")
        pairs = validate_pairs(
            args.experiment / "paired.csv", results, args.models, args.pair_columns, args.atol, args.pair_scale
        )
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка проверки: {error}\n")
    print_summary(results, args.models, pairs)


if __name__ == "__main__":
    main()
