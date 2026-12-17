"""Compare trajectory-loss and closed-loop checkpoint selection on saved runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, median

import torch

from ..__main__ import begin, fail, finish
from ..data import digest, verify_bundle
from . import pfl3_decoded_return, pfl3_steering
from .pfl3_decoded_return import load_return_network, return_trials
from .pfl3_steering import GOAL_BEARINGS, START_ERRORS, WALK_SPEED
from .reliable_evaluation import csv_rows


VALIDATION_BEARINGS = tuple(22.5 + 45 * i for i in range(8))
INTERLEAVED_BEARINGS = tuple(5.625 + 45 * i for i in range(8))
VALIDATION_GRIDS = {
    "standard": VALIDATION_BEARINGS,
    "dense": tuple(sorted(VALIDATION_BEARINGS + INTERLEAVED_BEARINGS)),
}
VALIDATION_ERRORS = (-120, -60, 0, 60, 120)


def candidates(training, manifest):
    """Include the trajectory-loss pick and every other saved update."""
    if manifest["kind"] != "home_vector_training_v1" or manifest["settings"]["benchmark"]:
        raise ValueError(f"Require a completed training run: {training}")
    selected = json.loads((training / "metrics.json").read_text())["selected_update"]
    yield selected, None
    for name in sorted(manifest["artifacts"]):
        match = re.fullmatch(r"checkpoint-update-(\d+)\.pt", name)
        if match is not None and (update := int(match[1])) != selected:
            yield update, update


@torch.inference_mode()
def evaluate(job):
    training, update, numbered_checkpoint, suite, (bearings, errors) = job
    network, circuit, dt, checkpoint = load_return_network(training, numbered_checkpoint)
    network.eval()
    if checkpoint["update"] != update:
        raise ValueError(f"Unexpected checkpoint update for {training}")
    identities = dict(training=str(training), update=update, suite=suite,
                      checkpoint_sha256=checkpoint["checkpoint_sha256"])
    trials = []
    for bearing, error, walks in return_trials(network, circuit, dt, bearings, errors):
        reference = walks["exact"][-1]
        last = walks["decoded"][-1]
        if not reference["reached_goal"] or reference["time_s"] <= 0:
            raise ValueError(f"Exact-bearing reference failed at {bearing}°, {error}°.")
        trials.append(dict(
            **identities, bearing_deg=bearing, heading_error_deg=error,
            arrived=bool(last["reached_goal"]),
            closest_approach_mm=min(row["distance_mm"] for row in walks["decoded"]),
            distance_walked_mm=last["time_s"] * WALK_SPEED,
            exact_distance_walked_mm=reference["time_s"] * WALK_SPEED,
            distance_ratio=last["time_s"] / reference["time_s"],
        ))
    by_bearing = {bearing: sum(row["arrived"] for row in trials if row["bearing_deg"] == bearing)
                  for bearing in bearings}
    ordered_arrivals = sorted(by_bearing.values())
    successful = [row["distance_ratio"] for row in trials if row["arrived"]]
    failed = [row["closest_approach_mm"] for row in trials if not row["arrived"]]
    summary = dict(**identities, arrivals=len(successful), starts=len(trials),
                   worst_bearing_arrivals=ordered_arrivals[0],
                   weakest_two_bearing_arrivals=sum(ordered_arrivals[:2]),
                   mean_failed_closest_approach_mm=float(mean(failed)) if failed else None,
                   median_success_distance_ratio=median(successful) if successful else None,
                   **{f"arrivals_{b:g}deg": count for b, count in by_bearing.items()})
    return summary, trials


def rank(row):
    distance = row["median_success_distance_ratio"]
    return (-row["arrivals"], -row["worst_bearing_arrivals"],
            distance if distance is not None else float("inf"), row["update"])


def rank_bearing_coverage(row):
    total, _, distance, update = rank(row)
    return (-row["weakest_two_bearing_arrivals"], total, distance, update)


def rank_closest_approach(row):
    total, worst_bearing, distance, update = rank(row)
    closest = row["mean_failed_closest_approach_mm"]
    return (total, closest if closest is not None else 0., worst_bearing, distance, update)


def rank_walked_distance(row):
    total, worst_bearing, distance, update = rank(row)
    return total, distance, worst_bearing, update


def auxiliary_disagreements(validation):
    """Compare successful-path lengths on starts completed by both tied checkpoints."""
    by_group = {}
    for summary, trials in validation:
        group = (summary["training"], summary["arrivals"])
        by_group.setdefault(group, []).append((summary, trials))
    for (training, arrivals), cases in by_group.items():
        for first, second in combinations(cases, 2):
            closest, other = sorted((first, second), key=lambda case: rank_closest_approach(case[0]))
            if rank_walked_distance(closest[0]) < rank_walked_distance(other[0]):
                continue
            closest_score, closest_trials = closest
            distance_score, distance_trials = other
            shared_differences = [
                a["distance_ratio"] - b["distance_ratio"]
                for a, b in zip(closest_trials, distance_trials, strict=True)
                if a["arrived"] and b["arrived"]
            ]
            yield dict(
                training=training, arrivals=arrivals,
                closest_approach_pick=closest_score["update"], walked_distance_pick=distance_score["update"],
                closest_pick_mean_failed_mm=closest_score["mean_failed_closest_approach_mm"],
                distance_pick_mean_failed_mm=distance_score["mean_failed_closest_approach_mm"],
                closest_pick_median_success_ratio=closest_score["median_success_distance_ratio"],
                distance_pick_median_success_ratio=distance_score["median_success_distance_ratio"],
                shared_successes=len(shared_differences),
                median_shared_success_ratio_difference=(median(shared_differences)
                                                        if shared_differences else None),
            )


def run(trainings, output, workers=1, validation_grid="standard"):
    paths = [Path(path).resolve() for path in trainings]
    if not paths or len(set(paths)) != len(paths) or workers < 1:
        raise ValueError("Provide distinct training runs and at least one worker.")
    hashes = {str(path): digest(path / "manifest.json") for path in paths}
    options = {path: dict(candidates(path, verify_bundle(path))) for path in paths}
    suites = {
        "validation": (VALIDATION_GRIDS[validation_grid], VALIDATION_ERRORS),
        "benchmark": (GOAL_BEARINGS, START_ERRORS),
    }
    jobs = [(path, update, number, "validation", suites["validation"]) for path, available in options.items()
            for update, number in available.items()]
    output, record = begin(
        output, "home_vector_pfl3_checkpoint_validation_v1",
        training_manifest_sha256=hashes, validation_grid=validation_grid, suites=suites,
        ranking=["total arrivals descending", "worst-bearing arrivals descending",
                 "median successful distance ratio ascending", "earlier update"],
        bearing_coverage_ranking=["sum of arrivals at the two weakest bearings descending",
                                  "total arrivals descending",
                                  "median successful distance ratio ascending", "earlier update"],
        closest_approach_ranking=["total arrivals descending", "mean closest approach on failed returns ascending",
                                  "worst-bearing arrivals descending",
                                  "median successful distance ratio ascending", "earlier update"],
        walked_distance_ranking=["total arrivals descending", "median successful distance ratio ascending",
                                 "worst-bearing arrivals descending", "earlier update"],
    )
    record["analysis_sha256"] = {Path(file).name: digest(file) for file in
                                 (__file__, pfl3_decoded_return.__file__, pfl3_steering.__file__)}
    torch.set_num_threads(1)
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            validation = list(pool.map(evaluate, jobs))
            winners = {}
            benchmark_jobs = []
            for path, available in options.items():
                loss_pick = next(iter(available))
                scores = [row for row, _ in validation if row["training"] == str(path)]
                winners[path] = {
                    "trajectory_loss": loss_pick,
                    "closed_loop": min(scores, key=rank)["update"],
                    "bearing_coverage": min(scores, key=rank_bearing_coverage)["update"],
                    "closest_approach": min(scores, key=rank_closest_approach)["update"],
                    "walked_distance": min(scores, key=rank_walked_distance)["update"],
                }
                benchmark_jobs.extend((path, update, available[update], "benchmark", suites["benchmark"])
                                      for update in dict.fromkeys(winners[path].values()))
            benchmark = list(pool.map(evaluate, benchmark_jobs))
        checks = {(row["training"], row["update"]): row for row, _ in validation}
        historical = {(row["training"], row["update"]): row for row, _ in benchmark}
        comparison = []
        for path, picks in winners.items():
            for rule, update in picks.items():
                key = str(path), update
                val, bench = checks[key], historical[key]
                if val["checkpoint_sha256"] != bench["checkpoint_sha256"]:
                    raise ValueError(f"Selection and benchmark used different checkpoints for {path}")
                comparison.append(dict(
                    training=str(path), rule=rule, update=update,
                    validation_arrivals=val["arrivals"], validation_worst_bearing=val["worst_bearing_arrivals"],
                    validation_weakest_two_bearings=val["weakest_two_bearing_arrivals"],
                    validation_mean_failed_closest_approach_mm=val["mean_failed_closest_approach_mm"],
                    **{f"benchmark_{k}": v for k, v in bench.items()
                       if k == "arrivals" or k.startswith("arrivals_")
                       or k in ("median_success_distance_ratio", "mean_failed_closest_approach_mm")},
                ))
        csv_rows(output / "validation_checkpoint_scores.csv", [row for row, _ in validation])
        csv_rows(output / "benchmark_checkpoint_scores.csv", [row for row, _ in benchmark])
        csv_rows(output / "return_trials.csv", [row for _, trials in validation + benchmark for row in trials])
        csv_rows(output / "selection_comparison.csv", comparison)
        csv_rows(output / "auxiliary_rule_disagreements.csv", list(auxiliary_disagreements(validation)))
        for path in paths:
            verify_bundle(path)
            if digest(path / "manifest.json") != hashes[str(path)]:
                raise ValueError(f"Training changed during evaluation: {path}")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--validation-grid", choices=VALIDATION_GRIDS, default="standard",
                        help="Use eight standard bearings or sixteen interleaved bearings.")
    args = parser.parse_args()
    print(json.dumps(run(args.training, args.output, args.workers, args.validation_grid), indent=2))


if __name__ == "__main__":
    main()
