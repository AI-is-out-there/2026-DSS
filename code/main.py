"""Run the Moscow bicycle parking experiments using the prepared data cache."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

from prepare_data import ROOT, cache_matches
from src.evaluation import assess_hypothesis, coverage_trace, covered_mask, evaluate, jaccard
from src.fuzzy import mamdani
from src.optimization import greedy_selection, ranked_selection, weighted_score

METHODS = ("weighted", "mamdani", "greedy", "combined")


def ensure_data(config, smoke=False, pbf=None, cache_only=False):
    data = ROOT / "data" / ("smoke" if smoke else "processed")
    if pbf is not None or not cache_matches(data, config, smoke):
        if cache_only:
            raise RuntimeError(f"No matching prepared data cache at {data}")
        command = [sys.executable, str(ROOT / "prepare_data.py")]
        if smoke:
            command.append("--smoke")
        if pbf is not None:
            command.extend(["--pbf", str(pbf)])
        subprocess.run(command, check=True)
    return data


def run_research(config, data, output, render=True):
    """Run the main comparison and OFAT scenarios without rebuilding data."""
    params = config["experiment"]
    k0, r0, alpha0 = (params[name] for name in ("K", "R", "alpha"))
    candidates = pd.read_csv(data / "candidates.csv", dtype={"candidate_id": str, "source_osm_id": str})
    demand = pd.read_csv(data / "demand_points.csv", dtype={"demand_id": str})
    parking = pd.read_csv(data / "existing_parking.csv", dtype={"osm_id": str})
    conflicts = load_npz(data / "candidate_conflicts.npz").tocsr()
    candidate_xy, demand_xy, parking_xy = (
        frame[["x", "y"]].to_numpy() for frame in (candidates, demand, parking)
    )
    weights = demand["w"].to_numpy(float)
    candidate_ids = candidates.candidate_id.to_numpy()
    radii = {}
    for radius in sorted(set(params["R_values"]) | {r0}):
        matrix = load_npz(data / f"coverage_R{radius}.npz").tocsr()
        baseline = demand[f"covered_existing_{radius}"].to_numpy(bool)
        features = candidates[["Demand", "Transit", "Cycling", f"ParkingGap_{radius}"]].to_numpy(float)
        start = perf_counter()
        suitability = mamdani(features)
        radii[radius] = (matrix, baseline, features, suitability, perf_counter() - start)

    def perform(method, k, radius, alpha, linear_weights):
        matrix, baseline, features, suitability, fuzzy_seconds = radii[radius]
        start = perf_counter()
        if method == "baseline":
            selected, reason = [], "existing_only"
        elif method in ("weighted", "mamdani"):
            scores = weighted_score(features, linear_weights) if method == "weighted" else suitability
            selected, reason = ranked_selection(scores, conflicts, k)
        else:
            selected, reason = greedy_selection(
                matrix, weights, baseline, conflicts, k, suitability, alpha if method == "combined" else 0
            )
        seconds = perf_counter() - start
        if method == "baseline":
            seconds = None
        elif method == "mamdani" or (method == "combined" and alpha > 0):
            seconds += fuzzy_seconds
        metrics = evaluate(
            selected, matrix, weights, baseline, demand_xy, parking_xy, candidate_xy, features, suitability
        )
        return selected, {
            "method": method, "K": k, "R": radius,
            "alpha": alpha if method == "combined" else (0 if method == "greedy" else None),
            "stop_reason": reason, "runtime_s": seconds, **metrics,
        }

    linear = params["linear_weights"]
    main = {"baseline": perform("baseline", 0, r0, alpha0, linear)}
    main.update({method: perform(method, k0, r0, alpha0, linear) for method in METHODS})
    primary = {method: row for method, (_, row) in main.items()}
    variations = []
    baseline_by_radius = {
        radius: perform("baseline", 0, radius, alpha0, linear)[1] for radius in radii
    }

    def add(parameter, value, methods, *, k=k0, radius=r0, alpha=alpha0, weights=linear):
        for method in methods:
            if k == k0 and radius == r0 and alpha == alpha0 and weights == linear:
                selected, row = main[method]
            else:
                selected, row = perform(method, k, radius, alpha, weights)
            ids = candidate_ids[selected].tolist()
            variations.append({
                "parameter": parameter, "value": str(value), **row,
                "baseline_weighted_coverage": baseline_by_radius[radius]["weighted_coverage"],
                "jaccard_to_main": jaccard(ids, candidate_ids[main[method][0]]),
                "candidate_ids": ids,
            })

    for k in sorted(set(params["K_values"]) | {k0}):
        add("K", k, METHODS, k=k)
    for radius in params["R_values"]:
        add("R", radius, METHODS, radius=radius)
    for alpha in params["alpha_values"]:
        add("alpha", alpha, ("combined",), alpha=alpha)
    for name, linear_weights in params["weight_scenarios"].items():
        add("weights", name, ("weighted",), weights=linear_weights)

    sensitivity = pd.DataFrame([{k: v for k, v in row.items() if k != "candidate_ids"} for row in variations])
    influence = (sensitivity.groupby(["parameter", "method"], sort=False)
                 .agg(min_jaccard=("jaccard_to_main", "min"),
                      min_coverage=("weighted_coverage", "min"),
                      max_coverage=("weighted_coverage", "max"))
                 .reset_index())
    influence["coverage_range_pp"] = 100 * (influence.max_coverage - influence.min_coverage)

    budget_scenarios = [row for row in variations if row["parameter"] == "K"]
    matrix, baseline, _, suitability, _ = radii[r0]
    greedy_order, greedy_stop = greedy_selection(matrix, weights, baseline, conflicts, len(candidates))
    trace = coverage_trace(greedy_order, matrix, weights, baseline)
    # A coverage bound obtained by allowing every candidate, including conflicting pairs.
    possible = baseline.copy()
    possible[matrix.indices] = True
    upper_bound = float(weights[possible].sum() / weights.sum())
    targets = []
    for target in params["coverage_targets"]:
        step = int(np.searchsorted(trace, target))
        achieved = step < len(trace)
        status = "reached" if achieved else (
            "above_geometric_bound" if target > upper_bound else "not_reached_by_greedy"
        )
        targets.append({
            "target": target, "status": status, "first_K": step if achieved else None,
            "coverage_at_first_K": float(trace[step]) if achieved else None,
            "coverage_before": float(trace[step - 1]) if achieved and step else None,
        })
    thresholds = {
        "R": r0, "actual_K_at_stop": len(greedy_order), "stop_reason": greedy_stop,
        "coverage_at_stop": float(trace[-1]), "geometric_upper_bound": upper_bound,
        "targets": targets,
    }

    recommendations = []
    for method in METHODS:
        selected = main[method][0]
        rows = candidates.iloc[selected].copy()
        rows.insert(0, "selection_order", range(1, len(rows) + 1))
        rows.insert(0, "method", method)
        rows["suitability"] = suitability[selected]
        recommendations.append(rows)
    recommendations = pd.concat(recommendations, ignore_index=True)
    comparison = pd.DataFrame(primary.values())
    result = {
        "experiment": params,
        "metadata": json.loads((data / "metadata.json").read_text()),
        "source": json.loads((data / "source.json").read_text()),
        "validation": json.loads((data / "validation.json").read_text()),
        "distance_model": "Euclidean. Unweighted mean over all positive-demand cells, to existing or selected parking.",
        "spacing_rule": "Candidate pairs at distance <= min_new_distance_m conflict.",
        "comparison": list(primary.values()),
        "selected_candidate_ids": {method: candidate_ids[main[method][0]].tolist() for method in METHODS},
        "baseline_by_radius": baseline_by_radius,
        "sensitivity": variations,
        "greedy_thresholds": thresholds,
        "sensitivity_summary": influence.to_dict("records"),
        "hypothesis": assess_hypothesis(primary),
    }
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(tables / "comparison.csv", index=False)
    sensitivity.to_csv(tables / "sensitivity.csv", index=False)
    influence.to_csv(tables / "sensitivity_summary.csv", index=False)
    recommendations.to_csv(tables / "recommendations.csv", index=False)
    sensitivity.loc[sensitivity.parameter == "K"].drop(columns=["parameter", "value"]).to_csv(
        tables / "budget_comparison.csv", index=False
    )
    target_table = pd.DataFrame(targets).astype({"first_K": "Int64"})
    target_table.assign(
        R=r0, actual_K_at_stop=len(greedy_order), coverage_at_stop=trace[-1],
        geometric_upper_bound=upper_bound, stop_reason=greedy_stop,
    ).to_csv(tables / "coverage_targets.csv", index=False)
    trail = pd.DataFrame({
        "K": np.arange(len(trace)), "candidate_id": [None, *candidate_ids[greedy_order]],
        "weighted_coverage": trace,
    })
    trail.to_csv(tables / "greedy_coverage_trace.csv", index=False)
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if render:
        from src.visualization import build_map, plot_figures

        geo_package = data / "map_layers.gpkg"
        plot_figures(geo_package, comparison, sensitivity, suitability, r0, thresholds, trace, output / "figures")
        candidate_rows = candidates.reset_index().set_index("candidate_id")["index"]
        scenario_masks = {
            (row["method"], row["K"]): ~covered_mask(candidate_rows.loc[row["candidate_ids"]], matrix, baseline)
            for row in budget_scenarios
        }
        build_map(geo_package, budget_scenarios, scenario_masks, demand.cell_id,
                  pd.Series(suitability, index=candidate_ids), k0, r0, output / "moscow_bike_parking.html")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run on central 4×4 km, with separate outputs")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--pbf", type=Path, help="Local complete Moscow OSM PBF")
    inputs.add_argument("--cache-only", action="store_true", help="Require existing prepared data")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    data = ensure_data(config, args.smoke, args.pbf, cache_only=args.cache_only)
    output = ROOT / "outputs"
    if args.smoke:
        output /= "smoke"
    result = run_research(config, data, output)
    columns = ["method", "actual_K", "weighted_coverage", "mean_distance_m", "stop_reason"]
    print(pd.DataFrame(result["comparison"])[columns].to_string(index=False))
    print(result["hypothesis"]["conclusion"])
    print(pd.DataFrame(result["greedy_thresholds"]["targets"])[["target", "first_K", "status"]].to_string(index=False))
    print(output)


if __name__ == "__main__":
    main()
