"""Audit the signed vDeltaE readout and test a vDeltaE-only coefficient refit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, encode, sample_protocol, write_json
from ..model import HomeVectorNetwork
from .decoder_contributions import contributions
from .pfl3_decoded_return import FrozenHomeEstimate
from .pfl3_steering import GOAL_BEARINGS, GOAL_DISTANCE_MM, START_ERRORS, WALK_SPEED, walk_to_goal
from .reliable_evaluation import csv_rows
from .retention_decoder import fit_readout, vector_rmse
from .statistics import direction_statistics
from .sugar_retrained_loops import load_selected_models


DESIGNS = {
    "fit": {"rotation": 0, "turn_rates": (120, -120, 90, -90, 0)},
    "validation": {"rotation": 15, "turn_rates": (108, -108, 0)},
    "test": {"rotation": 30, "turn_rates": (102, -102, 0)},
}
OUTBOUND_S, END_S, SAMPLE_S, LATE_S = 4., 16., .05, 7.
SOUTHWEST = np.array([-1, 1]) / np.sqrt(2)


def annotations(anatomy, body_ids):
    manifest = json.loads((anatomy / "coordinates.json").read_text())
    path = anatomy / "probe_bodies.csv"
    sha = digest(path)
    if manifest["status"] != "complete" or sha != manifest["artifact_sha256"][path.name]:
        raise ValueError("Require verified vDeltaE body annotations.")
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["type"] == "vDeltaE"]
    by_id = {int(row["bodyId"]): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(body_ids):
        raise ValueError("Checkpoint and annotation vDeltaE body IDs differ.")
    return [by_id[body] for body in body_ids], sha


def replay_protocols(design):
    """Return the rotated movement protocols used by the prescribed-path probes."""
    headings = list(range(design["rotation"], 360, 60))
    time = np.arange(round(END_S / SAMPLE_S) + 1) * SAMPLE_S
    curve_times = time[(time >= OUTBOUND_S) & (time < END_S)]
    protocols = []
    for turn in design["turn_rates"]:
        for heading in headings:
            path = [[0., heading, WALK_SPEED, 0.]]
            path.extend([t, (heading + (t - OUTBOUND_S) * turn) % 360, WALK_SPEED, 0.]
                        for t in curve_times)
            path.append([END_S, heading, 0., 0.])
            protocols.append(path)
    return time, headings, protocols


def replay(network, circuit, dt, design):
    """Replay all rotated paths in a split and sample at common time points."""
    time, headings, protocols = replay_protocols(design)
    samples = [sample_protocol(path, dt) for path in protocols]
    inputs = network.D.new_tensor(np.stack([encode(circuit, controls) for controls, _ in samples]))
    prediction, rates = network(inputs, dt)
    indices = np.rint(time / dt).astype(int)
    target = np.stack([target[indices] for _, target in samples])
    # The mean true vector over rotations is zero at every matching path time.
    np.testing.assert_allclose(target.reshape(-1, len(headings), len(time), 2).mean(axis=1),
                               0., atol=1e-10)
    return time, headings, rates[:, indices].numpy(), target, prediction[:, indices].numpy()


def score_rows(time, design, headings, target, predictions):
    late = (time >= LATE_S) & (time < END_S)
    n = len(headings)
    groups = {"all": slice(None)}
    for i, turn in enumerate(design["turn_rates"]):
        groups[str(turn)] = slice(i * n, (i + 1) * n)
    for name, estimated in predictions.items():
        for turn, select in groups.items():
            correct, pred = target[select], estimated[select]
            error = (pred - correct)[:, late].mean(axis=(0, 1))
            yield dict(readout=name, turn_deg_s=turn, vector_rmse_mm=vector_rmse(pred, correct),
                       **direction_statistics(pred, correct), late_mean_error_x_mm=error[0],
                       late_mean_error_y_mm=error[1], late_mean_error_southwest_mm=error @ SOUTHWEST)


def attribution(time, headings, turns, rates, target, addends, types, cells, weights, intercept):
    late = (time >= LATE_S) & (time < END_S)
    n = len(headings)
    vdeltae = np.flatnonzero(types == "vDeltaE")
    neuron_rows, population_rows = [], []
    for i, turn in enumerate(turns):
        select = slice(i * n, (i + 1) * n)
        late_addends = addends[select][:, late]
        mean_rates = rates[select][:, late].mean(axis=(0, 1))
        # Compare the six rotated versions at the same path time.
        rotated = late_addends.mean(axis=0)
        v_addends = late_addends[:, :, vdeltae]
        mean_by_heading = v_addends.mean(axis=1)
        variation = v_addends - rotated[None, :, vdeltae, :]
        modulation = np.sqrt(np.mean(np.sum(variation ** 2, axis=-1), axis=(0, 1)))
        for j, (index, body) in enumerate(zip(vdeltae, cells, strict=True)):
            x, y = mean_by_heading[:, j].mean(axis=0)
            original_x, original_y = weights["original"][:, index]
            refit_x, refit_y = weights["vdeltae_refit"][:, index]
            neuron_rows.append(dict(
                turn_deg_s=turn, body_id=int(body["bodyId"]), instance=body["instance"],
                annotation_column=body["annotation_column"],
                original_weight_x=original_x, original_weight_y=original_y,
                refit_weight_x=refit_x, refit_weight_y=refit_y,
                mean_rate=mean_rates[index],
                mean_x_mm=x, mean_y_mm=y, mean_southwest_mm=np.array([x, y]) @ SOUTHWEST,
                across_rotation_modulation_rms_mm=modulation[j],
            ))
        mean = rotated.mean(axis=0)
        pieces = {kind: mean[types == kind].sum(axis=0) for kind in sorted(set(types))}
        pieces["intercept"] = intercept
        pieces["total_error"] = mean.sum(axis=0) + intercept - target[select][:, late].mean(axis=(0, 1))
        for kind, vector in pieces.items():
            population_rows.append(dict(turn_deg_s=turn, component=kind, mean_x_mm=vector[0],
                                        mean_y_mm=vector[1], mean_southwest_mm=vector @ SOUTHWEST))
    return neuron_rows, population_rows


def loop_shifts(trial):
    """Compare centers between consecutive full turns after the initial 3 s."""
    time = np.array([row["time_s"] for row in trial])
    heading = np.array([row["heading_deg"] for row in trial])
    xy = np.array([(row["x_mm"], row["y_mm"]) for row in trial])
    turns = np.unwrap(np.deg2rad(heading)) / (2 * np.pi)
    crossings = np.flatnonzero((np.diff(np.floor(turns)) != 0) & (time[1:] >= 3.)) + 1
    for start, middle, end in zip(crossings, crossings[1:], crossings[2:]):
        # Ignore pairs interrupted by a reversal across the reference heading.
        first, second = turns[middle] - turns[start], turns[end] - turns[middle]
        if abs(first) > .9 and abs(second) > .9 and first * second > 0:
            shift = xy[middle:end].mean(axis=0) - xy[start:middle].mean(axis=0)
            yield time[start], time[middle], time[end], shift


def return_trials(network, circuit, dt, weights):
    """Use the same fixed PFL3 controller and outbound starts for both readouts."""
    estimate = FrozenHomeEstimate(network, circuit, dt)
    rows, shifts, traces = [], [], []
    for bearing in GOAL_BEARINGS:
        estimate.state.zero_()
        estimate.advance(bearing + 180, GOAL_DISTANCE_MM / WALK_SPEED)
        outbound_state = estimate.state.clone()
        for name, decoder in weights.items():
            network.D.copy_(torch.as_tensor(decoder, dtype=network.D.dtype))
            for error in START_ERRORS:
                estimate.state = outbound_state.clone()
                trial = walk_to_goal(bearing, error, home_estimate=estimate)
                traces.extend(dict(readout=name, **row) for row in trial)
                condition = dict(readout=name, initial_goal_bearing_deg=bearing, initial_heading_error_deg=error)
                rows.append(dict(**condition, reached_goal=trial[-1]["reached_goal"],
                                 initial_bearing_error_deg=trial[0]["bearing_error_deg"],
                                 closest_approach_mm=min(r["distance_mm"] for r in trial),
                                 end_time_s=trial[-1]["time_s"]))
                for start, middle, end, shift in loop_shifts(trial):
                    shifts.append(dict(**condition, start_s=start, middle_s=middle, end_s=end,
                                       shift_x_mm=shift[0], shift_y_mm=shift[1],
                                       shift_southwest_mm=shift @ SOUTHWEST))
    return rows, shifts, traces


@torch.inference_mode()
def run(training, anatomy, output):
    torch.set_num_threads(1)
    models, circuit, _, config, selection = load_selected_models(training)
    dt = config["dt_s"]
    network = HomeVectorNetwork(circuit)
    network.load_state_dict(models["original"].state_dict())
    network.eval()
    types = np.asarray(circuit.dynamic_types)
    vdeltae = np.flatnonzero(types == "vDeltaE")
    bodies, annotation_sha = annotations(anatomy, [circuit.dynamic_ids[i] for i in vdeltae])
    original = network.D.numpy().copy()
    intercept = network.d.numpy().copy()
    output, manifest = begin(
        output, "home_vector_vdeltae_readout_v1", training=str(training),
        checkpoint=selection["original"], anatomy=str(anatomy), annotations_sha256=annotation_sha,
        analysis_sha256=digest(__file__), neural_dt_s=dt, sample_dt_s=SAMPLE_S, designs=DESIGNS,
        outbound_s=OUTBOUND_S, end_s=END_S, late_start_s=LATE_S, rotation_spacing_deg=60,
        speed_mm_s=WALK_SPEED, initial_goal_bearings_deg=GOAL_BEARINGS, start_errors_deg=START_ERRORS,
        southwest_xy=SOUTHWEST.tolist(),
    )
    try:
        _, _, train, train_target, train_original = replay(network, circuit, dt, DESIGNS["fit"])
        _, _, val, val_target, val_original = replay(network, circuit, dt, DESIGNS["validation"])
        # Learn a residual in mm from vDeltaE rates alone, with no intercept.
        correction, ridge, grid = fit_readout(train[..., vdeltae].astype(float), train_target - train_original,
                                               val[..., vdeltae].astype(float), val_target - val_original)
        refit = original.copy()
        refit[:, vdeltae] += correction.T
        weights = {"original": original, "vdeltae_refit": refit}
        write_json(output / "fit.json", dict(selected_relative_ridge=ridge, candidates=grid,
                                           original_validation_rmse_mm=vector_rmse(val_original, val_target)))
        time, headings, rates, target, prediction = replay(network, circuit, dt, DESIGNS["test"])
        addends = contributions(rates.reshape(-1, network.size), original, intercept,
                                prediction.reshape(-1, 2))["absolute"]
        addends = addends.reshape(*rates.shape, 2)
        neurons, populations = attribution(time, headings, DESIGNS["test"]["turn_rates"], rates, target,
                                           addends, types, bodies, weights, intercept)
        csv_rows(output / "cell_contributions.csv", neurons)
        csv_rows(output / "population_contributions.csv", populations)
        predictions = {name: rates @ decoder.T + intercept for name, decoder in weights.items()}
        csv_rows(output / "heldout_scores.csv", list(score_rows(time, DESIGNS["test"], headings,
                                                              target, predictions)))
        np.savez_compressed(output / "heldout_replays.npz", time_s=time, headings_deg=headings,
                            turn_rates_deg_s=DESIGNS["test"]["turn_rates"], target_mm=target, rates=rates,
                            dynamic_ids=circuit.dynamic_ids, dynamic_types=types, intercept=intercept,
                            **weights)
        print("Finished held-out replays. Running paired PFL3 returns.", flush=True)
        returns, shifts, traces = return_trials(network, circuit, dt, weights)
        csv_rows(output / "return_summary.csv", returns)
        csv_rows(output / "return_loop_shifts.csv", shifts)
        csv_rows(output / "return_traces.csv", traces)
        finish(output, manifest)
    except Exception as error:
        fail(output, manifest, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--anatomy", type=Path, required=True, help="Saved population coordinate bundle")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    run(args.training, args.anatomy, args.output)


if __name__ == "__main__":
    main()
