"""Summarize Top-1, paired effects, and the behavior of clean requests."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import DURATIONS, LEVELS, NOISES, ROOT

NOISE_LABELS = {"white":"Белый шум","hum":"Моделируемый гул","speech":"Речь","music":"Посторонняя музыка"}
METHODS = ("correlation", "fingerprint")
PROCESSING = {"none":("Без очистки","#293F52","o"),
              "spectral":("Спектральное вычитание","#16675E","s"),
              "wavelet":("Вейвлеты","#AA531F","^")}


def load_predictions(output):
    paired = defaultdict(dict)
    with gzip.open(output/"predictions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            record["correct"] = int(record["correct"])
            key = tuple(record[column] for column in
                        ("track","seconds","start_sample","noise","snr_db","repeat","recognizer"))
            if record["processing"] in paired[key]:
                raise ValueError(f"Duplicate processing for {key}")
            paired[key][record["processing"]] = record
    if not paired or any(set(row)!=set(PROCESSING) for row in paired.values()):
        raise ValueError("Incomplete paired predictions")
    return paired


def accuracy_by_group(pairs):
    groups = defaultdict(list)
    for (_, seconds, _, noise, level, _, recognizer), answers in pairs.items():
        groups[recognizer, noise, level, seconds].append(answers)
    return groups


def accuracy(rows, process):
    return sum(row[process]["correct"] for row in rows) / len(rows)


def effect_rows(groups):
    aggregate = defaultdict(list)
    for (model, noise, level, seconds), rows in groups.items():
        aggregate[model, noise, "", ""].extend(rows)
        if noise!="clean":
            aggregate[model, "all_noise", "", seconds].extend(rows)
            aggregate[model, "all_noise", "", ""].extend(rows)
    groups = dict(groups) | dict(aggregate)
    rng = np.random.default_rng(2027)
    for (model, noise, level, seconds), rows in sorted(groups.items()):
        for process in ("spectral","wavelet"):
            grouped = defaultdict(list)
            for record in rows:
                baseline = record["none"]
                current = record[process]
                grouped[baseline["track"]].append(current["correct"] - baseline["correct"])
            counts = np.array([len(rows) for rows in grouped.values()])
            sums = np.array([sum(rows) for rows in grouped.values()])
            resampled = rng.integers(len(counts), size=(2000, len(counts)))
            delta = sums[resampled].sum(axis=1) / counts[resampled].sum(axis=1)
            si_change = [float(row[process]["si_sdr_db"])-float(row["none"]["si_sdr_db"])
                         for row in rows if row["none"]["si_sdr_db"]]
            yield {"recognizer":model, "noise":noise, "snr_db":level, "seconds":seconds,
                   "processing":process,"queries":len(rows),"tracks":len(counts),
                   "accuracy_raw":accuracy(rows,"none"), "accuracy_filtered":accuracy(rows,process),
                   "delta_pp":100 * sums.sum() / counts.sum(),
                   "ci_low_pp":100 * np.quantile(delta,.025), "ci_high_pp":100 * np.quantile(delta,.975),
                   "fixed":sum(row["none"]["correct"] < row[process]["correct"] for row in rows),
                   "broken":sum(row["none"]["correct"] > row[process]["correct"] for row in rows),
                   "si_sdr_delta_median_db":np.median(si_change) if si_change else None}


def plot_accuracy(groups, output):
    for model in METHODS:
        fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(7.8, 4.6))
        for axis, noise in zip(axes.flat, NOISES):
            for name,(label,color,marker) in PROCESSING.items():
                scores = [accuracy(groups[model,noise,str(db),"5"],name)*100
                          for db in sorted(LEVELS)]
                axis.plot(sorted(LEVELS),scores,label=label,color=color,marker=marker,lw=1.5,ms=4)
            axis.set_title(NOISE_LABELS[noise], loc="left")
            axis.set_ylim(-3,103)
            axis.set_yticks([0,25,50,75,100])
            axis.set_xticks(sorted(LEVELS))
            axis.grid(axis="y", alpha=.20)
            axis.spines[["top","right"]].set_visible(False)
        fig.supylabel("Точность Top-1, %",x=.018)
        fig.supxlabel("Входной SNR, дБ", y=.12)
        legend = axes[0,0].get_legend_handles_labels()
        fig.legend(*legend, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5,-.015))
        fig.tight_layout(rect=(.035,.13,1,1))
        fig.savefig(output/f"{model}_5s.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def write_summary(pairs, effects, output):
    clean = {}
    noisy = {}
    durations = {}
    for model in METHODS:
        rows = [answers for key, answers in pairs.items() if key[3]=="clean" and key[-1]==model]
        clean[model] = {"queries":len(rows)} | {p:accuracy(rows,p) for p in PROCESSING}
        noisy[model] = {}
        durations[model] = {}
        for noise in NOISES:
            rows = [answers for key,answers in pairs.items() if key[3]==noise and key[-1]==model]
            noisy[model][noise] = {"queries":len(rows)} | {p:accuracy(rows,p) for p in PROCESSING}
        for level in LEVELS:
            durations[model][level] = {
                secs:accuracy([answers for key,answers in pairs.items()
                               if key[4]==str(level) and key[1]==str(secs) and key[-1]==model],"none")
                for secs in DURATIONS
            }
    (output/"analysis.json").write_text(json.dumps(
        {"clean":clean,"noisy":noisy,"duration_at_snr_raw":durations,
         "aggregate_effects":[row for row in effects if not row["seconds"] and not row["snr_db"]]},
        ensure_ascii=False,indent=2,allow_nan=False
    )+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    args = parser.parse_args()
    pairs = load_predictions(args.results)
    groups = accuracy_by_group(pairs)
    effects = list(effect_rows(groups))
    with (args.results/"paired_effects.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(effects[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(effects)
    plot_accuracy(groups,args.results)
    write_summary(pairs,effects,args.results)


if __name__=="__main__":
    main()
