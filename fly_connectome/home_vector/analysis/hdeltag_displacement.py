"""Test whether a fixed hDeltaG readout preserves displacement under shared movement."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, write_json
from ..model import HomeVectorNetwork
from ..retention_training import probe_records
from .hdeltag_replay import column_order, replay_family
from .hdeltag_replay_setup import END_S, HEADINGS_DEG, SHARED_START_S
from .reliable_evaluation import csv_rows
from .sugar_retrained_loops import load_selected_models


CALIBRATION_HEADING = 0
SAMPLE_S = 0.1
HISTORIES = ("rest", "forward_4mm", "right_4mm", "closed_square")


def paths_at_heading(heading):
    family = {"heading_deg": heading,
              "protocol": [[0, heading, 0.25, 0], [END_S - SHARED_START_S, heading, 0, 0]]}
    return {record["history"]: record["protocol"] for record in probe_records(family)}


def pair_differences(array):
    return array[1:] - array[:1]


def calibration_matrix(bumps, targets):
    """Map anatomical difference vectors to millimeters with one orthogonal map and scale."""
    bump_energy = np.sum(bumps**2)
    if bump_energy <= 1e-20:
        raise ValueError("Calibration bumps have negligible amplitude.")
    left, singular, right = np.linalg.svd(bumps.T @ targets)
    return (left @ right) * (singular.sum() / bump_energy)


def replay_differences(network, circuit, paths, dt, start, columns, heading):
    targets, decoded, _, bumps = replay_family(
        network, circuit, paths, dt, start, columns, histories=HISTORIES, require_same_home=False
    )
    exact = pair_differences(targets[:, start:])
    angle = np.deg2rad(heading)
    forward = np.array([np.cos(angle), np.sin(angle)])
    right = np.array([-np.sin(angle), np.cos(angle)])
    expected = -4 * np.stack((forward, right, np.zeros(2)))
    np.testing.assert_allclose(exact, np.broadcast_to(expected[:, None], exact.shape), rtol=0, atol=1e-10)
    return exact, pair_differences(decoded[:, start:]), pair_differences(bumps[:, start:])


def measurement(vector, target):
    length = np.linalg.norm(vector)
    expected = np.linalg.norm(target)
    angle_error = None
    if length > 1e-10 and expected > 1e-10:
        cosine = (vector @ target) / (length * expected)
        angle_error = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    return {
        "x_mm": vector[0], "y_mm": vector[1], "length_mm": length,
        "error_mm": np.linalg.norm(vector - target), "angle_error_deg": angle_error,
    }


def plot_errors(output, time, exact, decoded, hdeltag, names):
    fig, axes = plt.subplots(1, len(names), figsize=(12, 3.6), sharey=True, layout="constrained")
    for i, (name, ax) in enumerate(zip(names, axes, strict=True)):
        for label, values in (("hΔG", hdeltag), ("Whole-network decoder", decoded)):
            errors = np.linalg.norm(values[:, i] - exact[:, i], axis=-1)
            line, = ax.plot(time, np.sqrt(np.mean(errors**2, axis=0)), label=label)
            for trace in errors:
                ax.plot(time, trace, alpha=0.15, color=line.get_color())
        ax.set_title(name.replace("_", " "))
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.supxlabel("Time since shared movement began (s)")
    fig.supylabel("Home-vector difference error (mm)")
    fig.savefig(output / "displacement_comparison.png", dpi=150)
    plt.close(fig)


def run(training, column_audit, output):
    models, circuit, _, config, selection = load_selected_models(training)
    dt = config["dt_s"]
    timing = np.array([SHARED_START_S, SAMPLE_S]) / dt
    if not np.allclose(timing, np.round(timing), atol=1e-7, rtol=0):
        raise ValueError("Replay and sample times must align with the archived timestep.")
    start, stride = np.round(timing).astype(int)
    column_path = column_audit / "landmark_distances.csv"
    audit_inputs = json.loads((column_audit / "manifest.json").read_text())["input_sha256"]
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
    paths = {heading: paths_at_heading(heading) for heading in (CALIBRATION_HEADING, *HEADINGS_DEG)}
    output, manifest = begin(output, "home_vector_hdeltag_displacement_v1",
                             checkpoint=selection["original"], dt_s=dt, sample_s=SAMPLE_S,
                             calibration_heading_deg=CALIBRATION_HEADING, test_headings_deg=HEADINGS_DEG,
                             column_audit_sha256=digest(column_path), anatomical_column_body_ids=ids)
    try:
        write_json(output / "protocols.json", paths)
        exact, _, bumps = replay_differences(
            network, circuit, paths[CALIBRATION_HEADING], dt, start, indices, CALIBRATION_HEADING
        )
        anchors = bumps[:2, 0]
        target_anchors = exact[:2, 0]
        transform = calibration_matrix(anchors, target_anchors)
        write_json(output / "calibration.json", {
            "anchor_time_s": 0, "anchor_histories": HISTORIES[1:3],
            "anatomical_vectors": anchors.tolist(), "true_home_vectors_mm": target_anchors.tolist(),
            "row_vector_transform": transform.tolist(), "mapped_vectors_mm": (anchors @ transform).tolist(),
            "method": "One orthogonal map (reflection allowed) and one scale, fitted to differences from rest.",
        })
        rows = []
        all_exact, all_decoded, all_hdeltag = [], [], []
        for heading in HEADINGS_DEG:
            exact, decoded, bumps = replay_differences(network, circuit, paths[heading], dt, start, indices, heading)
            hdeltag = bumps @ transform
            time = np.arange(exact.shape[1]) * dt
            sampled = slice(None, None, stride)
            all_exact.append(exact[:, sampled])
            all_decoded.append(decoded[:, sampled])
            all_hdeltag.append(hdeltag[:, sampled])
            for index, name in enumerate(HISTORIES[1:]):
                for step in range(0, len(time), stride):
                    target = exact[index, step]
                    row = {"heading_deg": heading, "history": name, "shared_time_s": round(time[step], 9),
                           "target_x_mm": target[0], "target_y_mm": target[1],
                           "bump_difference_x": bumps[index, step, 0],
                           "bump_difference_y": bumps[index, step, 1]}
                    for label, values in (("hdeltag", hdeltag), ("decoded", decoded)):
                        row.update({f"{label}_{key}": value for key, value in measurement(values[index, step], target).items()})
                    rows.append(row)
        csv_rows(output / "displacement_traces.csv", rows)
        plot_errors(output, time[sampled], np.stack(all_exact), np.stack(all_decoded),
                    np.stack(all_hdeltag), HISTORIES[1:])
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
    args = parser.parse_args()
    run(args.training, args.column_audit, args.output)


if __name__ == "__main__":
    main()
