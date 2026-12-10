"""Render both quantitative report figures from the archived CSV files."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd

from validate_results import MODELS, PAIR_COLUMNS

WIDTH = 151.8 / 25.4
ORDER = (MODELS[0], MODELS[2], MODELS[3], MODELS[1], MODELS[4], MODELS[5])
LABELS = ("MLP", "GCN без рёбер", "GCN, перемешанный", "GCN, исходный", "GraphSAGE", "GAT")


def plot_metrics(experiment, output):
    results = pd.read_csv(experiment / "results.csv")
    scores = results.groupby("model")["macro_f1"].agg(["mean", "std"]).loc[list(ORDER)] * 100
    fig, axis = plt.subplots(figsize=(WIDTH, 3.05), layout="constrained")
    axis.barh(LABELS, scores["mean"], xerr=scores["std"], color=["#bbbbbb"] * 3 + ["#555555"] * 3,
              capsize=3)
    axis.invert_yaxis()
    axis.set(xlim=(0, 100), xlabel="Macro-F1, % (среднее ± SD)")
    axis.set_axisbelow(True)
    axis.xaxis.grid(alpha=0.2)
    fig.savefig(output / "metrics.pdf")
    plt.close(fig)


def plot_paired(experiment, output):
    pairs = pd.read_csv(experiment / "paired.csv")
    scores = pairs.groupby("graph_seed")[list(PAIR_COLUMNS)].mean() * 100
    positions = np.arange(len(scores))
    fig, axis = plt.subplots(figsize=(WIDTH, 3.05), layout="constrained")
    axis.bar(positions - 0.18, scores[PAIR_COLUMNS[0]], 0.36, color="#444444",
             label="Исходный − без рёбер")
    axis.bar(positions + 0.18, scores[PAIR_COLUMNS[1]], 0.36, color="#aaaaaa",
             label="Исходный − перемешанный")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(positions, scores.index)
    axis.set(xlabel="Seed генерации графа", ylabel="Разность macro-F1, п. п.")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, borderpad=0)
    fig.savefig(output / "paired.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14, "pdf.fonttype": 42})
    args.output.mkdir(parents=True, exist_ok=True)
    plot_metrics(args.experiment, args.output)
    plot_paired(args.experiment, args.output)


if __name__ == "__main__":
    main()
