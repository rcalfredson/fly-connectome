"""Compare saved hDeltaG difference vectors with fixed-direction exponential decay."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..__main__ import begin, fail, finish
from ..data import digest, verify_bundle
from .reliable_evaluation import csv_rows


def compare(time, difference, leak_times):
    """Resolve the difference parallel and perpendicular to its initial vector."""
    initial_length = np.linalg.norm(difference[0])
    if initial_length <= 1e-10:
        raise ValueError("Initial difference is too small to define a reference direction.")
    parallel = difference[0] / initial_length
    perpendicular = np.array([-parallel[1], parallel[0]])
    components = difference @ np.column_stack((parallel, perpendicular)) / initial_length
    predictions = np.exp(-time[:, None] / leak_times)
    return initial_length, components, predictions


def load_replay(replay):
    manifest = verify_bundle(replay)
    if manifest["kind"] != "home_vector_hdeltag_matched_replay_v1":
        raise ValueError("Require a completed matched-square hDeltaG replay.")
    design = next(Path(path) for path in manifest["settings"]["input_sha256"]
                  if Path(path).name == "design.json")
    if digest(design) != manifest["settings"]["input_sha256"][str(design)]:
        raise ValueError("Replay design hash differs from the saved run.")
    with (replay / "square_pair_comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return manifest, json.loads(design.read_text()), rows


def run(replay, output):
    _, design, rows = load_replay(replay)
    leak_times = np.array(design["leak_times_s"])
    headings = sorted({int(row["heading_deg"]) for row in rows})
    output, record = begin(output, "home_vector_hdeltag_difference_v1",
                           replay=str(replay), replay_manifest_sha256=digest(replay / "manifest.json"),
                           leak_times_s=leak_times.tolist())
    try:
        summary, traces = [], []
        fig, axes = plt.subplots(len(headings), 2, figsize=(10, 2.4 * len(headings)), sharex=True,
                                 squeeze=False, layout="constrained")
        for heading, (ax_parallel, ax_perp) in zip(headings, axes, strict=True):
            selected = sorted((row for row in rows if int(row["heading_deg"]) == heading),
                              key=lambda row: float(row["shared_time_s"]))
            time = np.array([float(row["shared_time_s"]) for row in selected])
            if time[0] != 0 or (np.diff(time) <= 0).any():
                raise ValueError("Require unique, increasing samples beginning at shared time zero.")
            difference = np.array([[float(row["bump_difference_x"]), float(row["bump_difference_y"])]
                                   for row in selected])
            initial, components, predictions = compare(time, difference, leak_times)
            parallel, perpendicular = components.T
            length = np.linalg.norm(components, axis=1)
            peak = int(length.argmax())
            rmse = np.sqrt(np.mean((parallel[:, None] - predictions) ** 2 + perpendicular[:, None] ** 2, axis=0))
            summary.append({
                "heading_deg": heading, "initial_length": initial,
                "peak_length_relative_to_initial": length[peak], "peak_time_s": time[peak],
                "max_abs_perpendicular_relative_to_initial": np.max(np.abs(perpendicular)),
                **{f"leak_{tau:g}s_vector_rmse_relative_to_initial": error
                   for tau, error in zip(leak_times, rmse, strict=True)},
            })
            for t, along, across, norm, baselines in zip(time, parallel, perpendicular, length, predictions, strict=True):
                traces.append({
                    "heading_deg": heading, "shared_time_s": t, "parallel_relative_to_initial": along,
                    "perpendicular_relative_to_initial": across, "length_relative_to_initial": norm,
                    **{f"leak_{tau:g}s_parallel_relative_to_initial": value
                       for tau, value in zip(leak_times, baselines, strict=True)},
                })
            for tau, predicted in zip(leak_times, predictions.T, strict=True):
                ax_parallel.plot(time, predicted, label=f"{tau:g} s leak")
            ax_parallel.plot(time, parallel, color="black", lw=2, label="hΔG")
            ax_perp.axhline(0, color="gray", ls="--", label="All leaky predictions")
            ax_perp.plot(time, perpendicular, color="black", lw=2, label="hΔG")
            ax_parallel.set_ylabel(f"{heading}° heading")
            for ax in (ax_parallel, ax_perp):
                ax.grid(alpha=0.2)
        axes[0, 0].set_title("Along initial difference")
        axes[0, 1].set_title("Perpendicular to initial difference")
        axes[0, 0].legend(ncols=2)
        axes[0, 1].legend()
        fig.supxlabel("Time since shared movement began (s)")
        fig.suptitle("hΔG square-pair difference, relative to its initial length")
        fig.savefig(output / "difference_components.png", dpi=150)
        plt.close(fig)
        csv_rows(output / "difference_traces.csv", traces)
        csv_rows(output / "difference_summary.csv", summary)
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.replay, args.output)


if __name__ == "__main__":
    main()
