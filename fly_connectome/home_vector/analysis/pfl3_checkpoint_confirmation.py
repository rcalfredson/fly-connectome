"""Evaluate frozen checkpoint selections on a new suite of PFL3 returns."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import torch

from ..__main__ import begin, fail, finish
from ..data import digest, verify_bundle
from . import pfl3_checkpoint_validation, pfl3_decoded_return, pfl3_steering
from .pfl3_checkpoint_validation import candidates, evaluate
from .reliable_evaluation import csv_rows


CONFIRMATION_STARTS = (
    tuple(11.25 + 22.5 * i for i in range(16)),
    (-150, -90, -30, 30, 90, 150),
)
RULES = ("trajectory_loss", "closed_loop", "bearing_coverage")


def selection_rules(settings):
    return (*RULES, *(rule for rule in ("closest_approach", "walked_distance") if f"{rule}_ranking" in settings))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_selection(path, manifest, grid):
    if manifest["kind"] != "home_vector_pfl3_checkpoint_validation_v1":
        raise ValueError(f"Require a checkpoint selection bundle: {path}")
    settings = manifest["settings"]
    if settings.get("validation_grid", "standard") != grid:
        raise ValueError(f"Expected the {grid} validation grid in {path}")
    if set(CONFIRMATION_STARTS[0]) & {
        bearing for bearings, _ in settings["suites"].values() for bearing in bearings
    }:
        raise ValueError(f"Confirmation bearings overlap with an earlier suite in {path}")
    required = {"selection_comparison.csv", "validation_checkpoint_scores.csv"}
    if not required.issubset(manifest["artifacts"]):
        raise ValueError(f"Selection or checkpoint scores are missing from {path}")
    computations = {(row["training"], int(row["update"])): row["checkpoint_sha256"]
                    for row in read_csv(path / "validation_checkpoint_scores.csv")}
    picks = {}
    for row in read_csv(path / "selection_comparison.csv"):
        key = row["training"], row["rule"]
        update = int(row["update"])
        if key in picks:
            raise ValueError(f"Repeated selection in {path}: {key}")
        picks[key] = (update, computations[row["training"], update])
    expected = {(training, rule) for training in settings["training_manifest_sha256"]
                for rule in selection_rules(settings)}
    if set(picks) != expected:
        raise ValueError(f"Expected one pick per run and rule in {path}")
    return picks


def run(standard, dense, output, workers=1):
    if workers < 1:
        raise ValueError("Provide at least one worker.")
    sources = {"standard": Path(standard).resolve(), "dense": Path(dense).resolve()}
    hashes = {grid: digest(path / "manifest.json") for grid, path in sources.items()}
    manifests = {grid: verify_bundle(path) for grid, path in sources.items()}
    training_hashes = manifests["standard"]["settings"]["training_manifest_sha256"]
    if training_hashes != manifests["dense"]["settings"]["training_manifest_sha256"]:
        raise ValueError("Standard and dense selections must cover identical training bundles.")
    rules = selection_rules(manifests["standard"]["settings"])
    if rules != selection_rules(manifests["dense"]["settings"]):
        raise ValueError("Standard and dense selections must use the same ranking rules.")
    picks = {grid: read_selection(path, manifests[grid], grid) for grid, path in sources.items()}
    expected_checkpoints = {}
    for grid_picks in picks.values():
        for (training, _), (update, sha) in grid_picks.items():
            key = training, update
            if expected_checkpoints.setdefault(key, sha) != sha:
                raise ValueError(f"Selection bundles disagree on checkpoint identity: {key}")
    jobs = []
    for training, sha in training_hashes.items():
        path = Path(training)
        if digest(path / "manifest.json") != sha:
            raise ValueError(f"Training bundle changed since selection: {training}")
        available = dict(candidates(path, verify_bundle(path)))
        jobs.extend((path, update, available[update], "confirmation", CONFIRMATION_STARTS)
                    for run, update in expected_checkpoints if run == training)
    output, record = begin(
        output, "home_vector_pfl3_checkpoint_confirmation_v1",
        selection_sources={grid: str(path) for grid, path in sources.items()},
        selection_manifest_sha256=hashes, training_manifest_sha256=training_hashes,
        bearings_deg=CONFIRMATION_STARTS[0], heading_errors_deg=CONFIRMATION_STARTS[1],
        picks=[dict(grid=grid, training=training, rule=rule, update=update, checkpoint_sha256=sha)
               for grid, grid_picks in picks.items() for (training, rule), (update, sha) in grid_picks.items()],
    )
    record["analysis_sha256"] = {Path(file).name: digest(file) for file in (
        __file__, pfl3_checkpoint_validation.__file__, pfl3_decoded_return.__file__, pfl3_steering.__file__,
    )}
    torch.set_num_threads(1)
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            results = list(pool.map(evaluate, jobs))
        scores = {(row["training"], row["update"]): row for row, _ in results}
        for key, sha in expected_checkpoints.items():
            if scores[key]["checkpoint_sha256"] != sha:
                raise ValueError(f"Confirmation used a different checkpoint from selection: {key}")
        comparison = []
        for training in training_hashes:
            for rule in rules:
                row = dict(training=training, rule=rule)
                for grid in sources:
                    update, _ = picks[grid][training, rule]
                    score = scores[training, update]
                    row.update({f"{grid}_{field}": score[field] for field in (
                        "update", "arrivals", "starts", "worst_bearing_arrivals", "median_success_distance_ratio",
                    )})
                row["arrival_gain_dense_minus_standard"] = row["dense_arrivals"] - row["standard_arrivals"]
                comparison.append(row)
        csv_rows(output / "selection_confirmation.csv", comparison)
        csv_rows(output / "checkpoint_scores.csv", [row for row, _ in results])
        csv_rows(output / "return_trials.csv", [trial for _, trials in results for trial in trials])
        for grid, path in sources.items():
            verify_bundle(path)
            if digest(path / "manifest.json") != hashes[grid]:
                raise ValueError(f"Selection changed during confirmation: {path}")
        for training, sha in training_hashes.items():
            verify_bundle(training)
            if digest(Path(training) / "manifest.json") != sha:
                raise ValueError(f"Training changed during confirmation: {training}")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.standard, args.dense, args.output, args.workers), indent=2))


if __name__ == "__main__":
    main()
