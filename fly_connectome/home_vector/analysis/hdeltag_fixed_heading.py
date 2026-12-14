"""Compare square replays with turning or fixed body heading at matched world velocity."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, encode, sample_protocol, write_json
from ..model import HomeVectorNetwork
from .hdeltag_replay import HISTORIES, column_order, replay_family
from .hdeltag_replay_setup import END_S, HEADINGS_DEG, SHARED_START_S
from .hdeltag_turn_stop import SAMPLE_S, branch_protocols
from .reliable_evaluation import csv_rows
from .sugar_retrained_loops import load_selected_models


CONTINUATION_VELOCITIES = {
    "forward": (1, 0),
    "rightward": (0, 1),
    "backward": (-1, 0),
    "leftward": (0, -1),
}
SHARED_EDGE_START_S = SHARED_START_S - 1
SQUARE_HISTORIES = ("clockwise", "counterclockwise")


def fixed_heading(path, heading):
    """Rotate the body-relative velocity into the fixed heading's frame."""
    rows = []
    for time, original_heading, forward, right in path:
        theta = np.deg2rad((original_heading - heading) % 360)
        cosine, sine = np.cos(theta), np.sin(theta)
        rows.append([time, heading, forward * cosine - right * sine,
                     forward * sine + right * cosine])
    return rows


def continuation_paths(fixed, heading, forward, right):
    return {
        name: [row for row in path if row[0] < SHARED_START_S]
        + [[SHARED_START_S, heading, forward, right], [END_S, heading, 0, 0]]
        for name, path in fixed.items()
    }


def adjacent_square_paths(heading):
    """Trace adjacent squares at fixed body heading with a common forward final edge."""
    paths = {}
    for name, side in zip(SQUARE_HISTORIES, (1, -1), strict=True):
        paths[name] = [
            [0, heading, 0, side],
            [1, heading, -1, 0],
            [2, heading, 0, -side],
            [SHARED_EDGE_START_S, heading, 1, 0],
            [END_S, heading, 0, 0],
        ]
    return paths


def run(training, column_audit, output, vary_continuation=False, shared_final_edge=False):
    models, circuit, _, config, selection = load_selected_models(training)
    dt = config["dt_s"]
    shared_start_s = SHARED_EDGE_START_S if shared_final_edge else SHARED_START_S
    timing = np.array([SHARED_START_S, shared_start_s, 1, SAMPLE_S]) / dt
    if not np.allclose(timing, np.round(timing), atol=1e-7, rtol=0):
        raise ValueError("Replay and sampling times must align with the archived timestep.")
    closure, shared_start, prelude, stride = np.round(timing).astype(int)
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
    stem = "continuation_direction" if vary_continuation else "fixed_heading"
    if shared_final_edge:
        stem = "shared_final_edge"
    output, manifest = begin(output, f"home_vector_hdeltag_{stem}_v1",
                             checkpoint=selection["original"], dt_s=dt, sample_s=SAMPLE_S,
                             square_end_s=SHARED_START_S, shared_start_s=shared_start_s,
                             walking_speed_mm_s=1.0,
                             column_audit_sha256=digest(column_path), anatomical_column_body_ids=ids)
    try:
        summary, traces, families = [], [], {}
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(10, 6), layout="constrained")
        for heading, ax in zip(HEADINGS_DEG, axes.flat, strict=True):
            histories = HISTORIES
            if shared_final_edge:
                families[heading] = {"shared_final_edge": adjacent_square_paths(heading)}
                histories = SQUARE_HISTORIES
            else:
                turning = branch_protocols(heading, turn=False, stop=False, lead_in_speed=1.0)
                fixed = {name: fixed_heading(path, heading) for name, path in turning.items()}
                for name in HISTORIES:
                    moving_controls, moving_target = sample_protocol(turning[name], dt)
                    fixed_controls, fixed_target = sample_protocol(fixed[name], dt)
                    np.testing.assert_allclose(fixed_target, moving_target, atol=1e-10, rtol=0)
                    np.testing.assert_array_equal(fixed_controls[:, 0], heading)
                    np.testing.assert_array_equal(encode(circuit, fixed_controls[closure:]),
                                                  encode(circuit, moving_controls[closure:]))
                families[heading] = {"turning": turning, "fixed": fixed}
            if vary_continuation:
                families[heading] = {
                    name: continuation_paths(fixed, heading, *velocity)
                    for name, velocity in CONTINUATION_VELOCITIES.items()
                }
            reference_rates = None
            for condition, paths in families[heading].items():
                if shared_final_edge:
                    for path in paths.values():
                        controls, target = sample_protocol(path, dt)
                        np.testing.assert_allclose(target[closure], 0, atol=1e-10, rtol=0)
                        np.testing.assert_array_equal(
                            controls[shared_start:-1],
                            np.broadcast_to([heading, 1, 0], controls[shared_start:-1].shape),
                        )
                _, decoded, rates, bumps = replay_family(
                    network, circuit, paths, dt, shared_start, indices, histories=histories
                )
                if vary_continuation:
                    if reference_rates is None:
                        reference_rates = rates[:, :closure + 1]
                    else:
                        np.testing.assert_array_equal(rates[:, :closure + 1], reference_rates)
                    forward, right = CONTINUATION_VELOCITIES[condition]
                    direction_deg = (heading + round(np.rad2deg(np.arctan2(right, forward)))) % 360
                    labels = {"continuation": condition, "continuation_direction_deg": direction_deg}
                elif shared_final_edge:
                    labels = {}
                else:
                    labels = {"square_body_heading": condition}
                steps = np.arange(shared_start - prelude, len(bumps[0]), stride)
                time = np.round((steps - closure) * dt, 9)
                clockwise = histories.index("clockwise")
                counterclockwise = histories.index("counterclockwise")
                delta = bumps[counterclockwise, steps] - bumps[clockwise, steps]
                length = np.linalg.norm(delta, axis=1)
                early = np.flatnonzero((time >= 0) & (time <= 0.5))
                initial = length[early[0]]
                peak = early[length[early].argmax()]
                edge_metrics = {}
                if shared_final_edge:
                    edge = np.flatnonzero((steps >= shared_start) & (steps <= closure))
                    edge_peak = edge[length[edge].argmax()]
                    edge_metrics = {
                        "shared_input_onset_difference": length[edge[0]],
                        "shared_edge_peak_difference": length[edge_peak],
                        "shared_edge_peak_time_from_square_end_s": time[edge_peak],
                    }
                summary.append({
                    "heading_deg": heading, **labels,
                    **edge_metrics,
                    "closure_difference": initial, "lead_in_peak_difference": length[peak],
                    "peak_time_s": time[peak],
                    "peak_growth_ratio": length[peak] / initial if initial > 1e-10 else None,
                })
                for t, vector, norm, distance in zip(
                    time, delta, length,
                    np.linalg.norm(decoded[counterclockwise, steps] - decoded[clockwise, steps], axis=1),
                    strict=True,
                ):
                    traces.append({
                        "heading_deg": heading, **labels,
                        "time_from_square_end_s": t, "bump_difference_x": vector[0],
                        "bump_difference_y": vector[1], "bump_difference_length": norm,
                        "decoded_home_separation_mm": distance,
                    })
                label = condition if vary_continuation else f"{condition} body heading"
                if shared_final_edge:
                    label = "hΔG bump difference"
                ax.plot(time, length, label=label)
            ax.set_title(f"{heading}° body heading" if vary_continuation or shared_final_edge
                         else f"{heading}° lead-in")
            ax.axvline(0, color="gray", ls="--", label="Square closure")
            if shared_final_edge:
                ax.axvline(shared_start_s - SHARED_START_S, color="tab:orange", ls=":",
                           label="Shared inputs begin")
            ax.axvspan(0, 0.5, color="gray", alpha=0.1)
            ax.grid(alpha=0.2)
        axes[0, 0].legend()
        fig.supxlabel("Time since square ended (s)")
        fig.supylabel("hΔG bump difference (model rate units)")
        fig.savefig(output / f"{stem}_comparison.png", dpi=150)
        plt.close(fig)
        write_json(output / "protocols.json", families)
        csv_rows(output / f"{stem}_traces.csv", traces)
        csv_rows(output / f"{stem}_summary.csv", summary)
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
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--vary-continuation", action="store_true",
                            help="Compare four travel directions after the same fixed-heading squares")
    experiment.add_argument("--shared-final-edge", action="store_true",
                            help="Walk opposite loops around adjacent squares with the same final edge")
    args = parser.parse_args()
    run(args.training, args.column_audit, args.output, args.vary_continuation, args.shared_final_edge)


if __name__ == "__main__":
    main()
