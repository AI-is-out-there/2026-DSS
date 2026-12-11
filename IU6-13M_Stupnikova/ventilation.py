"""Reproduce the classroom ventilation experiment using only Python 3.10+."""

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median


ROOM_M3 = 180.0
OUTDOOR_PPM = 420.0
TARGET_PPM = 1000.0
CO2_L_S_PER_PERSON = 0.0042
FLOW_M3_H = (220.0, 480.0, 780.0)
POWER_W = (55.0, 140.0, 320.0)
SENSOR_NOISE_SD_PPM = 8.0
MIN_DWELL_MIN = 3
TREND_WINDOW_MIN = 5
MINUTES = 120
DEFAULT_BUDGET_KWH = 1.20
SENSITIVITY_BUDGETS_KWH = (1.00, 1.10, 1.30)
CENTER_GRID = range(750, 1111, 10)
NOISE_REPETITIONS = 60
NOISE_SEED_STRIDE = 1000

# Rows: low, medium, high CO2. Columns: falling, stable, growing.
# Modes: 0 = low, 1 = medium, 2 = high.
RULES = ((0, 0, 1), (0, 1, 2), (1, 2, 2))


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    initial_ppm: float
    seed: int
    occupancy: tuple[tuple[int, int], ...]

    def input_series(self):
        generator = random.Random(self.seed)
        people = [0] * MINUTES
        for index, (start, count) in enumerate(self.occupancy):
            end = self.occupancy[index + 1][0] if index + 1 < len(self.occupancy) else MINUTES
            people[start:end] = [count] * (end - start)
        noise = [generator.gauss(0.0, SENSOR_NOISE_SD_PPM) for _ in range(MINUTES)]
        return people, noise


CALIBRATION = (
    Scenario("cal_1", "Настройка 1", 520, 21, ((0, 0), (10, 24), (65, 2), (80, 20), (110, 0))),
    Scenario("cal_2", "Настройка 2", 710, 44, ((0, 8), (15, 29), (75, 12), (100, 0))),
    Scenario("cal_3", "Настройка 3", 580, 63, ((0, 0), (10, 14), (30, 27), (93, 0))),
)
EVALUATION = (
    Scenario("class", "Обычная пара", 490, 101, ((0, 0), (12, 22), (88, 0))),
    Scenario("burst", "Резкое заполнение", 710, 102, ((0, 0), (10, 30), (45, 25), (95, 0))),
    Scenario("break", "Пара, перемена, пара", 550, 103, ((0, 0), (8, 27), (52, 2), (68, 26), (110, 0))),
    Scenario("partial", "Неполная группа", 630, 104, ((0, 0), (15, 12), (37, 18), (77, 8), (96, 0))),
)


@dataclass
class Sample:
    minute: int
    people: int
    co2_start_ppm: float
    measured_ppm: float
    trend_ppm_min: float
    mode: int
    co2_end_ppm: float
    fan_kwh: float


def next_concentration(current_ppm, people, mode):
    """Exact solution of a mass balance over one minute at fixed airflow."""
    flow_m3_min = FLOW_M3_H[mode] / 60.0
    source_m3_min = people * CO2_L_S_PER_PERSON * 60.0 / 1000.0
    equilibrium_ppm = OUTDOOR_PPM + 1e6 * source_m3_min / flow_m3_min
    decay = math.exp(-flow_m3_min / ROOM_M3)
    return equilibrium_ppm + (current_ppm - equilibrium_ppm) * decay


def category(value, center, spacing):
    if value < center - spacing / 2:
        return 0
    if value >= center + spacing / 2:
        return 2
    return 1


def memberships(value, center, spacing):
    """Three piecewise-linear memberships centered on -1, 0 and 1."""
    relative = (value - center) / spacing
    low = min(1.0, max(0.0, -relative))
    high = min(1.0, max(0.0, relative))
    return (low, 1.0 - low - high, high)


def choose_mode(method, concentration, trend, center):
    if method == "fixed":
        return 1
    if method == "threshold":
        return RULES[category(concentration, center, 180)][category(trend, 0, 12)]
    # Zero-order Sugeno: product firing weights and a weighted mean of mode codes.
    level_weights = memberships(concentration, center, 180)
    trend_weights = memberships(trend, 0, 12)
    score = sum(
        level_weight * trend_weight * RULES[row][column]
        for row, level_weight in enumerate(level_weights)
        for column, trend_weight in enumerate(trend_weights)
    )
    return min(2, math.floor(score + 0.5))


def simulate(scenario, method, center=0):
    people_by_minute, noise = scenario.input_series()
    concentration = scenario.initial_ppm
    active_mode = 1 if method == "fixed" else 0
    last_switch = -MIN_DWELL_MIN
    measurements = []
    trace = []
    for minute, people in enumerate(people_by_minute):
        measured = concentration + noise[minute]
        measurements.append(measured)
        trend = 0.0
        if minute >= TREND_WINDOW_MIN:
            trend = (measured - measurements[-1 - TREND_WINDOW_MIN]) / TREND_WINDOW_MIN
        requested = choose_mode(method, measured, trend, center)
        if requested != active_mode and minute - last_switch >= MIN_DWELL_MIN:
            active_mode = requested
            last_switch = minute
        following = next_concentration(concentration, people, active_mode)
        trace.append(
            Sample(minute, people, concentration, measured, trend, active_mode,
                   following, POWER_W[active_mode] / 60_000.0)
        )
        concentration = following
    return trace


def summarize(trace):
    return {
        "minutes_over": sum(sample.co2_end_ppm > TARGET_PPM for sample in trace),
        "excess_ppm_min": sum(max(0.0, sample.co2_end_ppm - TARGET_PPM) for sample in trace),
        "energy_kwh": math.fsum(sample.fan_kwh for sample in trace),
        "peak_ppm": max(trace[0].co2_start_ppm, *(sample.co2_end_ppm for sample in trace)),
        "switches": sum(first.mode != second.mode for first, second in zip(trace, trace[1:])),
    }


def aggregate(metrics):
    return {
        "minutes_over": sum(metric["minutes_over"] for metric in metrics),
        "excess_ppm_min": math.fsum(metric["excess_ppm_min"] for metric in metrics),
        "energy_kwh": math.fsum(metric["energy_kwh"] for metric in metrics),
        "peak_ppm": max(metric["peak_ppm"] for metric in metrics),
        "switches": sum(metric["switches"] for metric in metrics),
    }


def calibrate(method, budget):
    candidates = []
    for center in CENTER_GRID:
        values = aggregate([summarize(simulate(s, method, center)) for s in CALIBRATION])
        if values["energy_kwh"] <= budget:
            candidates.append((center, values))
    if not candidates:
        raise ValueError(f"Калибровочный бюджет {budget:g} кВт·ч недостижим для {method}.")
    # Within budget, prioritize exceedance time, severity, then energy.
    return min(candidates, key=lambda item: (
        item[1]["minutes_over"], item[1]["excess_ppm_min"], item[1]["energy_kwh"], item[0]
    ))


def assess_noise_robustness(centers):
    """Use a new paired sensor noise sequence in each evaluation scenario."""
    rows = []
    for repetition in range(1, NOISE_REPETITIONS + 1):
        seed_offset = repetition * NOISE_SEED_STRIDE
        scenarios = [replace(scenario, seed=scenario.seed + seed_offset) for scenario in EVALUATION]
        threshold, fuzzy = (
            aggregate([summarize(simulate(scenario, method, centers[method])) for scenario in scenarios])
            for method in ("threshold", "fuzzy")
        )
        rows.append({
            "repetition": repetition,
            "seed_offset": seed_offset,
            "threshold_minutes_over": threshold["minutes_over"],
            "fuzzy_minutes_over": fuzzy["minutes_over"],
            "minutes_saved_by_fuzzy": threshold["minutes_over"] - fuzzy["minutes_over"],
            "threshold_energy_kwh": threshold["energy_kwh"],
            "fuzzy_energy_kwh": fuzzy["energy_kwh"],
            "fuzzy_energy_change_pct": 100 * (fuzzy["energy_kwh"] / threshold["energy_kwh"] - 1),
        })

    minutes_saved = [row["minutes_saved_by_fuzzy"] for row in rows]
    energy_change = [row["fuzzy_energy_change_pct"] for row in rows]
    summary = {
        "repetitions": len(rows),
        "noise_sd_ppm": SENSOR_NOISE_SD_PPM,
        "fuzzy_better": sum(value > 0 for value in minutes_saved),
        "equal": minutes_saved.count(0),
        "fuzzy_worse": sum(value < 0 for value in minutes_saved),
        "median_minutes_saved_by_fuzzy": median(minutes_saved),
        "min_minutes_saved_by_fuzzy": min(minutes_saved),
        "max_minutes_saved_by_fuzzy": max(minutes_saved),
        "median_fuzzy_energy_change_pct": median(energy_change),
        "min_fuzzy_energy_change_pct": min(energy_change),
        "max_fuzzy_energy_change_pct": max(energy_change),
    }
    return rows, summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(destination, budget):
    destination.mkdir(parents=True, exist_ok=True)
    centers = {}
    calibration_summary = {}
    for method in ("threshold", "fuzzy"):
        centers[method], calibration_summary[method] = calibrate(method, budget)

    trace_rows = []
    summary_rows = []
    for scenario in EVALUATION:
        for method in ("fixed", "threshold", "fuzzy"):
            trace = simulate(scenario, method, centers.get(method, 0))
            scenario_info = {"scenario": scenario.key, "label": scenario.label, "method": method}
            trace_rows.extend({**scenario_info, **asdict(sample)} for sample in trace)
            summary_rows.append({**scenario_info, **summarize(trace)})
    totals = {
        method: aggregate([row for row in summary_rows if row["method"] == method])
        for method in ("fixed", "threshold", "fuzzy")
    }
    noise_rows, robustness = assess_noise_robustness(centers)
    sensitivity = []
    for other_budget in SENSITIVITY_BUDGETS_KWH:
        for method in ("threshold", "fuzzy"):
            center, calibration = calibrate(method, other_budget)
            assessment = aggregate([
                summarize(simulate(scenario, method, center)) for scenario in EVALUATION
            ])
            sensitivity.append({
                "budget_kwh": other_budget, "method": method, "center_ppm": center,
                "calibration_energy_kwh": calibration["energy_kwh"], **assessment,
            })
    result = {
        "target_ppm": TARGET_PPM,
        "calibration_budget_kwh": budget,
        "minutes_per_scenario": MINUTES,
        "calibration": calibration_summary,
        "centers_ppm": centers,
        "results": summary_rows,
        "totals": totals,
        "noise_robustness": robustness,
        "sensitivity": sensitivity,
    }
    write_csv(destination / "trace.csv", trace_rows)
    write_csv(destination / "metrics.csv", summary_rows)
    write_csv(destination / "noise_robustness.csv", noise_rows)
    write_csv(destination / "sensitivity.csv", sensitivity)
    (destination / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--calibration-budget", type=float, default=DEFAULT_BUDGET_KWH)
    args = parser.parse_args()
    if not math.isfinite(args.calibration_budget) or args.calibration_budget <= 0:
        parser.error("--calibration-budget должен быть положительным конечным числом")
    try:
        result = run_experiment(args.output, args.calibration_budget)
    except ValueError as error:
        parser.error(str(error))
    robustness = result["noise_robustness"]
    print(f"{robustness['repetitions']} парных прогонов по четырём сценариям:")
    print(f"Нечёткий регулятор: меньше превышений — {robustness['fuzzy_better']}, "
          f"поровну — {robustness['equal']}, больше — {robustness['fuzzy_worse']}.")
    print(f"Медиана сэкономленных минут: {robustness['median_minutes_saved_by_fuzzy']:g}; "
          f"медиана изменения энергии: {robustness['median_fuzzy_energy_change_pct']:+.1f}%.")


if __name__ == "__main__":
    main()
