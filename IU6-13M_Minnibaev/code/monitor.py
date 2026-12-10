"""Сравнение правил тревоги по сохранённым парным оценкам."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'paired_nll.csv'
OUT = ROOT / 'results'
REPORT_ASSETS = ROOT / 'latex-report' / 'generated'
SEEDS = (11, 22, 33)
KINDS = ('original', 'paraphrase')
EPOCHS = (0, 1, 4, 12)
SCALES = (2, 4, 8)
WINDOW = 8
LENGTH = 64
START = 2 * max(SCALES)
DETECTION_WINDOW = 12
N_CAL = 10_000
N_TEST = 6_000
ALPHA = 0.05
RNG_SEED = 2609
METHODS = ('point', 'mean', 'haar', 'sugeno')
LABELS = ('Одиночный порог', 'Скользящее среднее', 'Вейвлет Хаара', 'Сугено')
COLORS = ('#687887', '#147574', '#b64a27', '#63468e')
LINE_STYLES = ('-', '--', '-.', ':')
MARKERS = ('o', 's', '^', 'D')
KIND_LABELS = ('Исходные тексты', 'Перефразировки')


def read_panels():
    groups = {}
    pair_splits = {}
    identities = {}
    with DATA.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            seed, epoch, pair = (int(row[key]) for key in ('seed', 'epoch', 'pair'))
            kind, split = row['kind'], row['split']
            assert pair_splits.setdefault(pair, split) == split
            ids = (row['candidate_doc'], row['control_doc'])
            assert identities.setdefault((seed, pair), ids) == ids and ids[0] != ids[1]
            values = groups.setdefault((seed, kind, split, epoch), {})
            assert pair not in values
            values[pair] = float(row['nll_control']) - float(row['nll_candidate'])

    panels = {}
    for seed in SEEDS:
        for kind in KINDS:
            for split in ('calibration', 'test'):
                pairs = sorted(pair for pair, label in pair_splits.items() if label == split)
                assert len(pairs) == 32
                panels[seed, kind, split] = {
                    epoch: np.array([groups[seed, kind, split, epoch][pair] for pair in pairs])
                    for epoch in EPOCHS
                }
    assert len(groups) == len(panels) * len(EPOCHS)
    return panels


def features(series):
    """Вычисляет признаки по замерам, доступным к моменту t."""
    prefix = np.pad(np.cumsum(series, axis=1), ((0, 0), (1, 0)))
    ends = np.arange(START, LENGTH + 1)
    point = series[:, ends - 1]
    mean = (prefix[:, ends] - prefix[:, ends - WINDOW]) / WINDOW
    haar = np.stack([
        (prefix[:, ends] - 2 * prefix[:, ends - m] + prefix[:, ends - 2 * m])
        / np.sqrt(2 * m) for m in SCALES
    ], axis=-1)
    return point, mean, haar


def score(raw, scaling):
    point, mean, haar = raw
    center, sd, haar_sd = scaling
    wavelet = (haar / haar_sd).max(axis=-1)
    level = 1 / (1 + np.exp(-((mean - center) / sd - 2)))
    jump = 1 / (1 + np.exp(-(wavelet - 2)))
    fuzzy = 0.55 * level * (1 - jump) + 0.35 * (1 - level) * jump + level * jump
    return dict(zip(METHODS, (point, mean, wavelet, fuzzy)))


def first_alarms(scores, threshold):
    alarm = scores > threshold
    return np.where(alarm.any(axis=1), alarm.argmax(axis=1) + START, LENGTH + 1)


def evaluate(panels):
    rng = np.random.default_rng(RNG_SEED)
    cal_ids = rng.integers(32, size=(N_CAL, LENGTH))
    test_ids = rng.integers(32, size=(N_TEST, LENGTH))
    onset = rng.integers(25, 41, size=N_TEST)
    after = np.arange(1, LENGTH + 1) >= onset[:, None]
    censor = np.arange(DETECTION_WINDOW)
    per_seed, limits = [], []
    para_scale_hits = np.zeros(len(SCALES), dtype=int)

    for seed in SEEDS:
        for kind in KINDS:
            cal = panels[seed, kind, 'calibration'][0][cal_ids]
            raw = features(cal)
            scaling = (raw[1].mean(), raw[1].std(), raw[2].std(axis=(0, 1)))
            calibrated = score(raw, scaling)
            threshold = {method: float(np.quantile(values.max(axis=1), 1 - ALPHA, method='higher'))
                         for method, values in calibrated.items()}
            baseline = panels[seed, kind, 'test'][0][test_ids]
            null_scores = score(features(baseline), scaling)
            fpr = {m: float((first_alarms(s, threshold[m]) <= LENGTH).mean())
                   for m, s in null_scores.items()}
            for method in METHODS:
                cal_alarm = first_alarms(calibrated[method], threshold[method])
                limits.append(dict(seed=seed, kind=kind, method=method, threshold=threshold[method],
                                   calibration_fpr=float((cal_alarm <= LENGTH).mean()), test_fpr=fpr[method]))

            for epoch in EPOCHS:
                post = panels[seed, kind, 'test'][epoch][test_ids]
                series = np.where(after, post, baseline)
                raw_test = features(series)
                for method, values in score(raw_test, scaling).items():
                    alarm = first_alarms(values, threshold[method])
                    delay = alarm - onset
                    hit = (delay >= 0) & (delay < DETECTION_WINDOW)
                    if epoch == 0:
                        assert np.array_equal(alarm, first_alarms(null_scores[method], threshold[method]))
                    if kind == 'paraphrase' and epoch == 12 and method == 'haar':
                        coefficients = raw_test[2][hit, alarm[hit] - START] / scaling[2]
                        para_scale_hits += np.bincount(coefficients.argmax(axis=1), minlength=len(SCALES))
                    per_seed.append(dict(seed=seed, kind=kind, epoch=epoch, method=method,
                                         fpr=fpr[method], early=float((delay < 0).mean()),
                                         hit=float(hit.mean()),
                                         median_delay=float(np.median(delay[hit])) if hit.any() else None,
                                         delays=delay[hit], cdf=(hit[:, None] & (delay[:, None] <= censor)).mean(axis=0)))
    pooled = []
    for kind in KINDS:
        for epoch in EPOCHS:
            for method in METHODS:
                selected = [r for r in per_seed if (r['kind'], r['epoch'], r['method']) == (kind, epoch, method)]
                delay = np.concatenate([r['delays'] for r in selected])
                pooled.append(dict(kind=kind, epoch=epoch, method=method,
                                   **{key: float(np.mean([r[key] for r in selected]))
                                      for key in ('fpr', 'early', 'hit')},
                                   median_delay=float(np.median(delay)) if len(delay) else None,
                                   cdf=np.mean([r['cdf'] for r in selected], axis=0).tolist()))
    diagnostics = {
        'point_calibration_max_probability_single_pair': 1 - (31 / 32) ** (LENGTH - START + 1),
        'paraphrase_epoch12_haar_hit_counts_by_scale': dict(zip(SCALES, para_scale_hits.tolist())),
    }
    return per_seed, pooled, limits, diagnostics


def write_csv(name, rows, exclude=()):
    fields = [key for key in rows[0] if key not in exclude]
    with (OUT / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def make_plots(pooled, panels):
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next(name for name in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif')
                if name in available_fonts)
    plt.rcParams.update({
        'font.family': font,
        'font.size': 10, 'legend.fontsize': 9, 'axes.spines.top': False,
        'axes.spines.right': False, 'pdf.fonttype': 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85), sharey=True, layout='constrained')
    for kind, title, ax in zip(KINDS, KIND_LABELS, axes):
        for method, label, color, style, marker in zip(METHODS, LABELS, COLORS, LINE_STYLES, MARKERS):
            vals = [r for r in pooled if r['kind'] == kind and r['method'] == method]
            ax.plot(EPOCHS, [r['hit'] * 100 for r in vals], color=color, linestyle=style,
                    marker=marker, markersize=4, label=label, lw=1.5)
        ax.set(title=title, xlabel='Число эпох', xticks=EPOCHS, ylim=(-2, 104))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Обнаружено, %')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2, frameon=False)
    fig.savefig(REPORT_ASSETS / 'detection.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85), sharey=True, layout='constrained')
    for epoch, ax in zip((1, 12), axes):
        for method, label, color, style in zip(METHODS, LABELS, COLORS, LINE_STYLES):
            row = next(r for r in pooled if r['kind'] == 'original' and r['epoch'] == epoch and r['method'] == method)
            ax.step(range(DETECTION_WINDOW), np.array(row['cdf']) * 100, where='post',
                    label=label, color=color, linestyle=style, lw=1.5)
        ax.set(title=f'Эпоха {epoch}', xlabel='Задержка, парных замеров', xlim=(0, 11), ylim=(-2, 104))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Обнаружено, %')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2, frameon=False)
    fig.savefig(REPORT_ASSETS / 'timing.pdf')
    plt.close(fig)

    signals = []
    for kind in KINDS:
        for epoch in EPOCHS:
            by_seed = [panels[seed, kind, 'test'][epoch] for seed in SEEDS]
            signals.append(dict(kind=kind, epoch=epoch, mean_nll_gap=float(np.mean(by_seed)),
                                mean_seed_sd=float(np.std(by_seed, axis=1).mean()),
                                seed_min=float(np.min(np.mean(by_seed, axis=1))),
                                seed_max=float(np.max(np.mean(by_seed, axis=1)))))
    write_csv('signal.csv', signals)
    return signals


def write_tables(pooled, signals, diagnostics):
    def decimal(value, precision=1):
        return f'{value:.{precision}f}'.replace('.', '{,}')

    def rate(value):
        return decimal(100 * value, precision=2 if 0 < 100 * value < .1 else 1)

    with (REPORT_ASSETS / 'numbers.tex').open('w', encoding='utf-8') as stream:
        para = {row['epoch']: row['mean_seed_sd'] for row in signals if row['kind'] == 'paraphrase'}
        first = {row['method']: row['median_delay'] for row in pooled
                 if row['kind'] == 'original' and row['epoch'] == 1}
        hits = diagnostics['paraphrase_epoch12_haar_hit_counts_by_scale']
        macros = {
            'CalMaxChance': rate(diagnostics['point_calibration_max_probability_single_pair']),
            'ParaBaseSd': decimal(para[0], precision=3),
            'ParaFineSd': decimal(para[12], precision=3),
            'ShortScaleShare': rate(hits[SCALES[0]] / sum(hits.values())),
            'MeanFirstDelay': str(round(first['mean'])),
            'SugenoFirstDelay': str(round(first['sugeno'])),
        }
        for name, value in macros.items():
            print(f'\\newcommand{{\\{name}}}{{{value}}}', file=stream)
        for kind, suffix in zip(KINDS, ('Orig', 'Para')):
            null = [r for r in pooled if r['kind'] == kind and r['epoch'] == 0]
            signal = [r for r in signals if r['kind'] == kind]
            gaps = [decimal(r['mean_nll_gap'], precision=3) for r in signal]
            print(f'\\newcommand{{\\Gaps{suffix}}}{{' + '$' + '$, $'.join(gaps) + '$}', file=stream)
            print(f'\\newcommand{{\\Rows{suffix}}}{{%', file=stream)
            for method, label, base in zip(METHODS, LABELS, null):
                rows = [r for r in pooled if r['kind'] == kind and r['method'] == method]
                cells = [f'${rate(base["fpr"])}$'] + [f'${rate(r["hit"])}$' for r in rows]
                cells.append(f'${decimal(rows[-1]["median_delay"])}$')
                print(' & '.join([label, *cells]) + r' \\', file=stream)
            print('}', file=stream)


def main():
    OUT.mkdir(exist_ok=True)
    REPORT_ASSETS.mkdir(parents=True, exist_ok=True)
    panels = read_panels()
    per_seed, pooled, limits, diagnostics = evaluate(panels)
    write_csv('by_seed.csv', per_seed, ('delays', 'cdf'))
    write_csv('summary.csv', pooled, ('cdf',))
    write_csv('thresholds.csv', limits)
    signals = make_plots(pooled, panels)
    write_tables(pooled, signals, diagnostics)
    payload = {'metrics': pooled, 'signal': signals, 'diagnostics': diagnostics}
    (OUT / 'figures_data.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
