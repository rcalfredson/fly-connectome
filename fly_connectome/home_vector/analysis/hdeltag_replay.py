"""Measure the hDeltaG bump on the saved matched-square replays."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, encode, sample_protocol
from ..model import HomeVectorNetwork
from .hdeltag_replay_setup import direction
from .reliable_evaluation import csv_rows
from .sugar_retrained_loops import load_selected_models


HISTORIES = ("wait", "clockwise", "counterclockwise")


def column_order(circuit, path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assignments = {
        statistic: sorted((int(row["nearest_landmark_column"]), int(row["body_id"]))
                          for row in rows if row["statistic"] == statistic)
        for statistic in ("median", "mean")
    }
    columns, ids = zip(*assignments["median"])
    expected = {body for body, kind in zip(circuit.dynamic_ids, circuit.dynamic_types)
                if kind == "hDeltaG"}
    if (columns != tuple(range(1, 9)) or set(ids) != expected
            or assignments["median"] != assignments["mean"]):
        raise ValueError("Require matching mean and median assignments for all eight hDeltaG columns.")
    return ids, [circuit.dynamic_ids.index(body) for body in ids]


def bump_vectors(rates):
    """First spatial harmonic in anatomical column coordinates, in rate units."""
    angles = 2 * np.pi * np.arange(8) / 8
    basis = np.column_stack((np.cos(angles), np.sin(angles)))
    return (rates - rates.mean(axis=-1, keepdims=True)) @ basis * (2 / 8)


def angular_separation(a, b):
    if a in ("", None) or b in ("", None):
        return None
    return abs((float(b) - float(a) + 180) % 360 - 180)


def replay_family(network, circuit, paths, dt, start, column_indices, histories=HISTORIES, *,
                  require_same_home=True):
    samples = [sample_protocol(paths[name], dt) for name in histories]
    controls, targets = map(np.stack, zip(*samples))
    inputs = np.stack([encode(circuit, path) for path in controls]).astype(np.float32)
    np.testing.assert_array_equal(inputs[:, start:], np.broadcast_to(inputs[0, start:], inputs[:, start:].shape))
    if require_same_home:
        np.testing.assert_allclose(targets[:, start:], np.broadcast_to(targets[0, start:], targets[:, start:].shape),
                                   rtol=0, atol=1e-10)
    with torch.inference_mode():
        decoded, rates = network(torch.from_numpy(inputs), dt)
    hdeltag = rates.numpy()[:, :, column_indices].astype(float)
    decoded = decoded.numpy()
    if not np.isfinite(hdeltag).all() or not np.isfinite(decoded).all():
        raise ValueError("Replay produced nonfinite activity or decoded vectors.")
    return targets, decoded, hdeltag, bump_vectors(hdeltag)


def plot_results(output, predictions, pairs, heading, baseline_columns):
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, layout="constrained")
    time = [row["shared_time_s"] for row in pairs if row["heading_deg"] == heading]
    selected = [row for row in pairs if row["heading_deg"] == heading]
    axes[0].plot(time, [row["phase_separation_deg"] for row in selected], color="black",
                 label="hΔG", lw=2)
    for key in baseline_columns:
        delay = key.startswith("delay")
        axes[0].plot(time, [row[key] for row in selected], "--" if delay else "-",
                     drawstyle="steps-post" if delay else "default",
                     label=key.removesuffix("_phase_separation_deg").replace("_", " "))
    for name in HISTORIES:
        rows = [row for row in predictions if row["heading_deg"] == heading and row["history"] == name]
        axes[1].plot(time, [row["bump_amplitude"] for row in rows], label=name)
    axes[2].plot(time, [row["decoded_home_separation_mm"] for row in selected], color="black")
    axes[2].axhline(0, linestyle="--", color="gray", label="True home-vector separation")
    axes[0].set_ylabel("Square pair phase separation (°)")
    axes[1].set_ylabel("hΔG amplitude (model units)")
    axes[2].set_ylabel("Decoded square pair separation (mm)")
    axes[2].set_xlabel("Time since shared movement began (s)")
    axes[0].legend(ncols=3)
    axes[1].legend()
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(f"Matched histories, shared heading {heading}°")
    fig.savefig(output / f"heading_{heading}.png", dpi=150)
    plt.close(fig)


def run(training, setup, column_audit, output):
    design_path = setup / "design.json"
    prediction_path = setup / "trajectory_predictions.csv"
    column_path = column_audit / "landmark_distances.csv"
    audit_manifest = column_audit / "manifest.json"
    design = json.loads(design_path.read_text())
    models, circuit, _, config, selection = load_selected_models(training)
    dt = design["dt_s"]
    if dt != config["dt_s"]:
        raise ValueError("Replay setup and frozen checkpoint have different simulation steps.")
    for name in ("circuit.json", "training_config.json"):
        expected = [value for path, value in design["input_sha256"].items() if Path(path).name == name]
        if expected != [digest(training / name)]:
            raise ValueError(f"Replay setup was made with a different {name}.")
    audit_inputs = json.loads(audit_manifest.read_text())["input_sha256"]
    audit_circuits = [value for path, value in audit_inputs.items() if Path(path).name == "circuit.json"]
    if audit_circuits != [digest(training / "circuit.json")]:
        raise ValueError("Column audit was made with a different circuit.")
    ids, indices = column_order(circuit, column_path)
    network = HomeVectorNetwork(circuit)
    network.load_state_dict(models["original"].state_dict())
    network.eval()
    frozen_state = {name: tensor.clone() for name, tensor in network.state_dict().items()}
    torch.set_num_threads(1)
    with prediction_path.open(newline="") as stream:
        baselines = {(int(row["heading_deg"]), row["history"], float(row["shared_time_s"])): row
                     for row in csv.DictReader(stream)}
    baseline_columns = {
        key.replace("_direction_deg", "_phase_separation_deg"): key
        for key in next(iter(baselines.values())) if key.endswith("_direction_deg")
    }
    times = sorted({time for _, _, time in baselines})
    start = round(design["shared_start_s"] / dt)
    input_paths = (design_path, prediction_path, column_path, audit_manifest, training / "manifest.json")
    input_hashes = {str(path): digest(path) for path in input_paths}
    output, manifest = begin(
        output, "home_vector_hdeltag_matched_replay_v1",
        checkpoint=selection["original"], input_sha256=input_hashes,
        anatomical_column_body_ids=ids, dt_s=dt, absolute_phase_calibrated=False,
        phase_convention="C1 = 0 degrees, increasing 45 degrees per anatomical column.",
    )
    try:
        traces, pairs = [], []
        for heading, paths in design["protocols_by_heading_deg"].items():
            heading = int(heading)
            targets, decoded, rates, bumps = replay_family(network, circuit, paths, dt, start, indices)
            for time in times:
                step = start + round(time / dt)
                phases = [direction(vector) for vector in bumps[:, step]]
                for index, name in enumerate(HISTORIES):
                    baseline = baselines[heading, name, time]
                    expected = [float(baseline[f"true_home_{axis}_mm"]) for axis in ("x", "y")]
                    np.testing.assert_allclose(targets[index, step], expected, atol=1e-10, rtol=0)
                    traces.append({
                        **baseline, "heading_deg": heading, "shared_time_s": time,
                        **{f"rate_C{column}": rate for column, rate in enumerate(rates[index, step], 1)},
                        "mean_activity": rates[index, step].mean(),
                        "bump_x": bumps[index, step, 0],
                        "bump_y": bumps[index, step, 1],
                        "bump_amplitude": np.linalg.norm(bumps[index, step]),
                        "bump_phase_deg": phases[index],
                        "decoded_home_x_mm": decoded[index, step, 0],
                        "decoded_home_y_mm": decoded[index, step, 1],
                    })
                clockwise = baselines[heading, "clockwise", time]
                counterclockwise = baselines[heading, "counterclockwise", time]
                delta = bumps[2, step] - bumps[1, step]
                pairs.append({
                    "heading_deg": heading, "shared_time_s": time,
                    "phase_separation_deg": angular_separation(phases[1], phases[2]),
                    "minimum_square_bump_amplitude": np.linalg.norm(bumps[1:, step], axis=1).min(),
                    "bump_difference_x": delta[0], "bump_difference_y": delta[1],
                    "bump_difference_amplitude": np.linalg.norm(delta),
                    "decoded_home_separation_mm": np.linalg.norm(decoded[2, step] - decoded[1, step]),
                    **{column: angular_separation(clockwise[key], counterclockwise[key])
                       for column, key in baseline_columns.items()},
                })
            plot_results(output, traces, pairs, heading, baseline_columns)
        csv_rows(output / "replay_traces.csv", traces)
        csv_rows(output / "square_pair_comparison.csv", pairs)
        for name, tensor in network.state_dict().items():
            torch.testing.assert_close(tensor, frozen_state[name], rtol=0, atol=0)
        for path in input_paths:
            if digest(path) != input_hashes[str(path)]:
                raise ValueError(f"Replay input changed during the run: {path}")
        finish(output, manifest)
    except Exception as error:
        fail(output, manifest, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--column-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.training, args.setup, args.column_audit, args.output)


if __name__ == "__main__":
    main()
