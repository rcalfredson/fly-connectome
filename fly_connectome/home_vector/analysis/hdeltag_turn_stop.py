"""Replay matched square histories with independently varied heading and speed."""

import argparse
import csv
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, verify_bundle, write_json
from ..model import HomeVectorNetwork
from .hdeltag_difference import compare
from .hdeltag_replay import column_order, replay_family
from .hdeltag_replay_setup import END_S, HEADINGS_DEG, LEAK_TIMES_S, SHARED_START_S, protocols
from .reliable_evaluation import csv_rows
from .sugar_retrained_loops import load_selected_models


BRANCH_S = SHARED_START_S + 0.5
TURN_DEG = 45
SAMPLE_S = 0.05
LEAD_IN_SPEEDS = (0.25, 1.0)
CONDITIONS = {
    "hold_walk": (False, False),
    "turn_walk": (True, False),
    "hold_stop": (False, True),
    "turn_stop": (True, True),
}


def branch_protocols(heading, turn, stop, lead_in_speed=0.25):
    """Change body heading while holding the world velocity fixed in the walk arms."""
    turn_deg = TURN_DEG if turn else 0
    angle = np.deg2rad(turn_deg)
    speed = 0 if stop else lead_in_speed
    return {
        history: path[:-2] + [
            [SHARED_START_S, heading, lead_in_speed, 0],
            [BRANCH_S, (heading + turn_deg) % 360,
             speed * np.cos(angle), -speed * np.sin(angle)],
            [END_S, (heading + turn_deg) % 360, 0, 0],
        ]
        for history, path in protocols(heading).items()
    }


def summarize(heading, time, differences, branch_time):
    """Measure the two factors and their interaction in the bump-vector plane."""
    initial, _, _ = compare(time, differences["hold_walk"], np.array(LEAK_TIMES_S))
    post = (time >= branch_time) & (time <= branch_time + 1)
    before = time <= branch_time
    vectors = {name: delta / initial for name, delta in differences.items()}
    length = np.linalg.norm(vectors["hold_walk"][before], axis=1)
    growth_peak = int(length.argmax())
    turn_walk = vectors["turn_walk"] - vectors["hold_walk"]
    turn_stop = vectors["turn_stop"] - vectors["hold_stop"]
    effects = {
        "turn_while_walking": turn_walk,
        "turn_while_stopped": turn_stop,
        "stop_without_turn": vectors["hold_stop"] - vectors["hold_walk"],
        "stop_with_turn": vectors["turn_stop"] - vectors["turn_walk"],
        "turn_stop_interaction": turn_stop - turn_walk,
    }
    return {
        "heading_deg": heading,
        "initial_bump_difference": initial,
        "lead_in_peak_length_ratio": length[growth_peak],
        "lead_in_peak_time_s": time[before][growth_peak],
        **{f"{name}_peak_first_second_ratio": np.linalg.norm(delta[post], axis=1).max()
           for name, delta in effects.items()},
    }


def plot_lead_in_comparison(output, rows, reference, settings):
    previous = verify_bundle(reference)
    if previous["kind"] != "home_vector_hdeltag_turn_stop_v1":
        raise ValueError("Require a completed turn/stop reference run.")
    old_settings = previous["settings"]
    for field in ("checkpoint", "dt_s", "sample_s", "square_end_s", "branch_s",
                  "turn_deg", "anatomical_column_body_ids", "column_audit_sha256"):
        if old_settings[field] != settings[field]:
            raise ValueError(f"Lead-in runs differ in {field}.")
    old_speed = old_settings.get("lead_in_speed_mm_s", 0.25)
    speed = settings["lead_in_speed_mm_s"]
    if old_speed == speed:
        raise ValueError("The two lead-in speeds must differ.")
    old_paths = json.loads((reference / "protocols.json").read_text())
    for heading in HEADINGS_DEG:
        for condition, factors in CONDITIONS.items():
            if old_paths[str(heading)][condition] != branch_protocols(heading, *factors, old_speed):
                raise ValueError("Reference paths differ from the expected turn/stop design.")
    with (reference / "turn_stop_traces.csv").open(newline="") as stream:
        old_rows = list(csv.DictReader(stream))

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(9, 6), layout="constrained")
    summary = []
    for heading, ax in zip(HEADINGS_DEG, axes.flat, strict=True):
        peaks = {"heading_deg": heading}
        for name, traces, lead_speed in (("reference", old_rows, old_speed), ("current", rows, speed)):
            selected = [row for row in traces if int(row["heading_deg"]) == heading
                        and row["condition"] == "hold_walk"
                        and float(row["time_from_square_end_s"]) <= BRANCH_S - SHARED_START_S]
            time = np.array([float(row["time_from_square_end_s"]) for row in selected])
            delta = np.array([[float(row["bump_difference_x"]), float(row["bump_difference_y"])]
                              for row in selected])
            if name == "reference":
                reference_time, initial_delta = time, delta[0]
            else:
                np.testing.assert_array_equal(time, reference_time)
                np.testing.assert_array_equal(delta[0], initial_delta)
            length = np.array([float(row["length_relative_to_initial"]) for row in selected])
            peak = int(length.argmax())
            peaks.update({f"{name}_speed_mm_s": lead_speed, f"{name}_peak_ratio": length[peak],
                          f"{name}_peak_time_s": time[peak]})
            ax.plot(time, length, label=f"{lead_speed:g} mm/s")
        summary.append(peaks)
        ax.set_title(f"{heading}° heading")
        ax.axhline(1, color="gray", ls=":")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.supxlabel("Time since square ended (s)")
    fig.supylabel("Difference length relative to square closure")
    fig.savefig(output / "lead_in_speed_comparison.png", dpi=150)
    plt.close(fig)
    csv_rows(output / "lead_in_speed_comparison.csv", summary)


def run(training, column_audit, output, lead_in_speed=0.25, reference=None):
    models, circuit, _, config, selection = load_selected_models(training)
    dt = config["dt_s"]
    timing = np.array([SHARED_START_S, BRANCH_S, SAMPLE_S]) / dt
    if not np.allclose(timing, np.round(timing), atol=1e-7, rtol=0):
        raise ValueError("Lead-in and sample times must align with the archived timestep.")
    start, branch, stride = np.round(timing).astype(int)
    column_path = column_audit / "landmark_distances.csv"
    audit_manifest = column_audit / "manifest.json"
    audit_inputs = json.loads(audit_manifest.read_text())["input_sha256"]
    if [value for path, value in audit_inputs.items() if Path(path).name == "circuit.json"] != [
        digest(training / "circuit.json")
    ]:
        raise ValueError("Column audit was made with a different circuit.")
    ids, indices = column_order(circuit, column_path)
    network = HomeVectorNetwork(circuit)
    network.load_state_dict(models["original"].state_dict())
    network.eval()
    frozen_state = {name: tensor.clone() for name, tensor in network.state_dict().items()}
    torch.set_num_threads(1)
    families = {heading: {name: branch_protocols(heading, *factors, lead_in_speed)
                          for name, factors in CONDITIONS.items()} for heading in HEADINGS_DEG}
    branch_time = round((branch - start) * dt, 9)
    output, manifest = begin(output, "home_vector_hdeltag_turn_stop_v1",
                             checkpoint=selection["original"], dt_s=dt, sample_s=SAMPLE_S,
                             square_end_s=SHARED_START_S, branch_s=BRANCH_S, turn_deg=TURN_DEG,
                             lead_in_speed_mm_s=lead_in_speed,
                             reference_manifest_sha256=digest(reference / "manifest.json") if reference else None,
                             column_audit_sha256=digest(column_path), anatomical_column_body_ids=list(ids))
    try:
        write_json(output / "protocols.json", families)
        rows, summary = [], []
        fig, axes = plt.subplots(len(families), 2, sharex=True, squeeze=False,
                                 figsize=(10, 2.4 * len(families)), layout="constrained")
        for (heading, paths), (ax_length, ax_cross) in zip(families.items(), axes, strict=True):
            results = {name: replay_family(network, circuit, trials, dt, start, indices)
                       for name, trials in paths.items()}
            for hold, turn in (("hold_walk", "turn_walk"), ("hold_stop", "turn_stop")):
                np.testing.assert_allclose(results[hold][0], results[turn][0], atol=1e-10, rtol=0)
            reference_targets, reference_decoded, reference_rates, _ = results["hold_walk"]
            for targets, decoded, rates, _ in results.values():
                np.testing.assert_array_equal(targets[:, :branch + 1], reference_targets[:, :branch + 1])
                np.testing.assert_array_equal(decoded[:, :branch + 1], reference_decoded[:, :branch + 1])
                np.testing.assert_array_equal(rates[:, :branch + 1], reference_rates[:, :branch + 1])
            for name in ("hold_stop", "turn_stop"):
                targets = results[name][0]
                np.testing.assert_array_equal(targets[:, branch:],
                                              np.broadcast_to(targets[:, branch:branch + 1], targets[:, branch:].shape))
            steps = np.arange(start, reference_targets.shape[1], stride)
            time = np.round((steps - start) * dt, 9)
            differences = {name: bumps[2, steps] - bumps[1, steps]
                           for name, (_, _, _, bumps) in results.items()}
            summary.append(summarize(heading, time, differences, branch_time))
            for name, delta in differences.items():
                _, components, ideal = compare(time, delta, np.array(LEAK_TIMES_S))
                length = np.linalg.norm(components, axis=1)
                decoded = results[name][1]
                decoded_distance = np.linalg.norm(decoded[2, steps] - decoded[1, steps], axis=1)
                for t, vector, (along, across), norm, distance in zip(
                    time, delta, components, length, decoded_distance, strict=True
                ):
                    rows.append({
                        "heading_deg": heading, "condition": name, "time_from_square_end_s": t,
                        "bump_difference_x": vector[0], "bump_difference_y": vector[1],
                        "length_relative_to_initial": norm, "parallel_relative_to_initial": along,
                        "perpendicular_relative_to_initial": across,
                        "decoded_home_separation_mm": distance,
                    })
                ax_length.plot(time, length, label=name.replace("_", " "))
                ax_cross.plot(time, components[:, 1], label=name.replace("_", " "))
            ax_length.fill_between(time, ideal.min(axis=1), ideal.max(axis=1),
                                   color="gray", alpha=0.2, label="Ideal leak range")
            ax_cross.axhline(0, color="gray", ls="--", label="All ideal leaks")
            ax_length.set_ylabel(f"{heading}° heading")
            for ax in (ax_length, ax_cross):
                ax.axvline(branch_time, color="gray", ls=":", label="Turn / stop branch")
                ax.grid(alpha=0.2)
        axes[0, 0].set_title("Difference length")
        axes[0, 1].set_title("Perpendicular to initial difference")
        axes[0, 0].legend(ncols=2)
        fig.supxlabel("Time since square ended (s)")
        fig.suptitle("hΔG square-pair difference, relative to its initial length")
        fig.savefig(output / "turn_stop_comparison.png", dpi=150)
        plt.close(fig)
        csv_rows(output / "turn_stop_traces.csv", rows)
        csv_rows(output / "turn_stop_summary.csv", summary)
        if reference is not None:
            plot_lead_in_comparison(output, rows, reference, manifest["settings"])
        for name, tensor in network.state_dict().items():
            torch.testing.assert_close(tensor, frozen_state[name], rtol=0, atol=0)
        finish(output, manifest)
    except Exception as error:
        fail(output, manifest, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--column-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lead-in-speed", type=float, choices=LEAD_IN_SPEEDS, default=0.25,
                        help="Speed after square closure and in the subsequent walk arms (mm/s)")
    parser.add_argument("--reference", type=Path, help="Completed run with a different lead-in speed")
    args = parser.parse_args()
    run(args.training, args.column_audit, args.output, args.lead_in_speed, args.reference)


if __name__ == "__main__":
    main()
