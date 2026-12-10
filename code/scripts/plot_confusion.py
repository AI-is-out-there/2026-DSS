"""Build aggregate confusion matrices from existing predictions."""

import argparse
from collections import defaultdict
from pathlib import Path

from validate_results import COUNTS, MODELS, RUN_KEYS, TEST_SIZE, csv_rows, expected_pairs, require, seed_key


def aggregate(path, models):
    matrices = defaultdict(dict)
    for location, row in csv_rows(path, (*RUN_KEYS, "model", *COUNTS)):
        model = row["model"]
        if model not in models:
            continue
        key = seed_key(row)
        require(key not in matrices[model], f"{location}: повтор ключа {key} для {model}")
        counts = tuple(int(row[column]) for column in COUNTS)
        require(min(counts) >= 0 and sum(counts) == TEST_SIZE, f"{location}: матрица {counts}")
        matrices[model][key] = counts

    expected = expected_pairs()
    totals = {}
    for model in models:
        require(matrices[model].keys() == expected, f"{model}: неполный или неверный набор запусков")
        totals[model] = tuple(map(sum, zip(*matrices[model].values())))
    return totals


def plot(matrices, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = min(2, len(matrices))
    rows = (len(matrices) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(3.25 * columns + 0.4, 3.2 * rows + 0.8),
        squeeze=False, layout="constrained"
    )
    maximum = max(max(counts) for counts in matrices.values())
    labels = {"GCN": "GCN с исходными рёбрами",
              "GCN-no-edges": "GCN без межузловых рёбер",
              "GCN-rewired": "GCN с перемешанными рёбрами"}
    for axis, (model, (tn, fp, fn, tp)) in zip(axes.flat, matrices.items()):
        matrix = ((tn, fp), (fn, tp))
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for row, values in enumerate(matrix):
            for column, count in enumerate(values):
                color = "white" if count > 0.6 * maximum else "black"
                axis.text(column, row, str(count), ha="center", va="center", color=color, fontsize=15)
        axis.set_title(labels.get(model, model))
        axis.set_xticks((0, 1))
        axis.set_yticks((0, 1))
    for axis in axes.flat[len(matrices):]:
        axis.set_visible(False)
    fig.supxlabel("Предсказанный класс")
    fig.supylabel("Истинный класс")
    fig.suptitle("15 запусков, 720 тестовых предсказаний на конфигурацию\n0 — норма, 1 — требует вмешательства")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", default=(MODELS[4], *MODELS[1:4]))
    args = parser.parse_args()
    try:
        require(len(set(args.models)) == len(args.models), "Имена конфигураций должны различаться")
        matrices = aggregate(args.results, args.models)
        plot(matrices, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка построения матриц: {error}\n")
    for model, (tn, fp, fn, tp) in matrices.items():
        print(f"{model}: TN={tn}, FP={fp}, FN={fn}, TP={tp}")


if __name__ == "__main__":
    main()
