"""Compare hDeltaG difference vectors during matched walking and pausing."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..__main__ import begin, fail, finish
from ..data import digest, sample_protocol
from .hdeltag_difference import compare, load_replay
from .reliable_evaluation import csv_rows


def verify_matched_designs(straight, pause):
    for field in ("dt_s", "shared_start_s", "leak_times_s", "delays_s"):
        if straight[field] != pause[field]:
            raise ValueError(f"Replay designs differ in {field}.")
    straight_paths = straight["protocols_by_heading_deg"]
    pause_paths = pause["protocols_by_heading_deg"]
    if straight_paths.keys() != pause_paths.keys():
        raise ValueError("Replay designs cover different headings.")
    dt = straight["dt_s"]
    start = round(straight["shared_start_s"] / dt)
    for heading, histories in straight_paths.items():
        if histories.keys() != pause_paths[heading].keys():
            raise ValueError(f"Replay designs cover different histories at heading {heading}.")
        for history, walking in histories.items():
            moving, _ = sample_protocol(walking, dt)
            stopped, _ = sample_protocol(pause_paths[heading][history], dt)
            np.testing.assert_array_equal(moving[:start], stopped[:start])
            np.testing.assert_array_equal(moving[start:, ::2], stopped[start:, ::2])
            np.testing.assert_array_equal(stopped[start:, 1:], 0)
            if (moving[start:-1, 1] <= 0).any() or moving[-1, 1] != 0:
                raise ValueError("Straight continuation must move forward until the final sample.")


def difference_series(rows, heading):
    selected = sorted((row for row in rows if int(row["heading_deg"]) == heading),
                      key=lambda row: float(row["shared_time_s"]))
    time = np.array([float(row["shared_time_s"]) for row in selected])
    if not len(time) or time[0] != 0 or (np.diff(time) <= 0).any():
        raise ValueError(f"Require increasing samples from shared time zero at heading {heading}.")
    difference = np.array([[float(row["bump_difference_x"]), float(row["bump_difference_y"])]
                           for row in selected])
    return time, difference


def run(straight, pause, output):
    straight_manifest, straight_design, straight_rows = load_replay(straight)
    pause_manifest, pause_design, pause_rows = load_replay(pause)
    for field in ("checkpoint", "anatomical_column_body_ids", "phase_convention"):
        if straight_manifest["settings"][field] != pause_manifest["settings"][field]:
            raise ValueError(f"Replay settings differ in {field}.")
    verify_matched_designs(straight_design, pause_design)
    headings = sorted(map(int, straight_design["protocols_by_heading_deg"]))
    leak_times = np.asarray(straight_design["leak_times_s"])
    output, record = begin(output, "home_vector_hdeltag_continuations_v1",
                           straight_manifest_sha256=digest(straight / "manifest.json"),
                           pause_manifest_sha256=digest(pause / "manifest.json"),
                           straight=str(straight), pause=str(pause), early_window_s=1)
    try:
        summary, traces = [], []
        fig, axes = plt.subplots(len(headings), 2, figsize=(10, 2.4 * len(headings)), sharex=True,
                                 squeeze=False, layout="constrained")
        for heading, (ax_length, ax_perp) in zip(headings, axes, strict=True):
            time, moving = difference_series(straight_rows, heading)
            pause_time, stopped = difference_series(pause_rows, heading)
            np.testing.assert_array_equal(time, pause_time)
            np.testing.assert_array_equal(moving[0], stopped[0])
            initial, moving_components, predictions = compare(time, moving, leak_times)
            _, stopped_components, _ = compare(time, stopped, leak_times)
            early = time <= 1
            metrics = {"heading_deg": heading, "initial_length": initial}
            for name, components, color in (
                ("straight", moving_components, "tab:blue"), ("pause", stopped_components, "tab:orange")
            ):
                parallel, perpendicular = components.T
                length = np.linalg.norm(components, axis=1)
                metrics.update({
                    f"{name}_early_peak_ratio": length[early].max(),
                    f"{name}_early_peak_time_s": time[early][length[early].argmax()],
                    f"{name}_early_max_abs_perpendicular_ratio": np.abs(perpendicular[early]).max(),
                    f"{name}_final_ratio": length[-1],
                })
                for t, along, across, norm in zip(time, parallel, perpendicular, length, strict=True):
                    traces.append({
                        "heading_deg": heading, "continuation": name, "shared_time_s": t,
                        "parallel_relative_to_initial": along,
                        "perpendicular_relative_to_initial": across,
                        "length_relative_to_initial": norm,
                    })
                ax_length.plot(time, length, color=color, label=name)
                ax_perp.plot(time, perpendicular, color=color, label=name)
            summary.append(metrics)
            ax_length.fill_between(time, predictions.min(axis=1), predictions.max(axis=1),
                                   color="gray", alpha=0.2, label="Ideal leak range")
            ax_perp.axhline(0, color="gray", ls="--", label="All ideal leaks")
            ax_length.set_ylabel(f"{heading}° heading")
            for ax in (ax_length, ax_perp):
                ax.grid(alpha=0.2)
        axes[0, 0].set_title("Difference length")
        axes[0, 1].set_title("Perpendicular to initial difference")
        for ax in axes[0]:
            ax.legend()
        fig.supxlabel("Time since shared continuation began (s)")
        fig.suptitle("hΔG square-pair difference, relative to its initial length")
        fig.savefig(output / "continuation_comparison.png", dpi=150)
        plt.close(fig)
        csv_rows(output / "continuation_summary.csv", summary)
        csv_rows(output / "continuation_traces.csv", traces)
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--straight", type=Path, required=True, help="Completed straight replay")
    parser.add_argument("--pause", type=Path, required=True, help="Completed pause replay")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    run(args.straight, args.pause, args.output)


if __name__ == "__main__":
    main()
