"""Compare cellwise-capped decoder corrections with a frozen recurrent circuit."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, verify_bundle
from ..model import HomeVectorNetwork
from .pfl3_decoded_return import FrozenHomeEstimate
from .pfl3_steering import DT_S, GOAL_BEARINGS, GOAL_DISTANCE_MM, START_ERRORS, WALK_SPEED, walk_to_goal, wrap_degrees
from .reliable_evaluation import csv_rows
from .sugar_retrained_loops import load_selected_models
from .vdeltae_readout import DESIGNS, replay, score_rows


CAP_MM = .5
ARMS = ("vdeltae_capped", "all_cells_capped")


def fit_capped(rates, residual, peaks, cap):
    """Fit a residual with one Euclidean ball per cell in peak-rate units."""
    active = peaks > 0
    if not active.any():
        return np.zeros((len(peaks), 2))
    design = rates[..., active].reshape(-1, active.sum()).astype(float) / peaks[active]
    targets = residual.reshape(-1, 2)
    gram = design.T @ design / len(design)
    cross = design.T @ targets / len(design)
    count = len(gram)

    def objective(flat):
        weights = flat.reshape(count, 2)
        product = gram @ weights
        return np.sum(weights * (product / 2 - cross)), (product - cross).ravel()

    def slack(flat):
        return 1. - np.sum((flat.reshape(count, 2) / cap) ** 2, axis=1)

    def slack_jacobian(flat):
        return -2 * np.repeat(np.eye(count), 2, axis=1) * flat / cap ** 2

    result = minimize(objective, np.zeros(count * 2), jac=True, method="SLSQP",
                      constraints=[dict(type="ineq", fun=slack, jac=slack_jacobian)],
                      options=dict(ftol=1e-11, maxiter=1000))
    if not result.success or np.min(slack(result.x)) < -1e-7:
        raise RuntimeError(f"Capped fit did not converge: {result.message}")
    # Project away roundoff at the constraint boundary.
    correction = result.x.reshape(count, 2)
    correction *= np.minimum(1., cap / np.maximum(np.linalg.norm(correction, axis=1), cap))[:, None]
    weights = np.zeros((len(peaks), 2))
    weights[active] = correction / peaks[active, None]
    return weights


class CappedHomeEstimate(FrozenHomeEstimate):
    """Clamp rates only in the additive correction when they exceed fit peaks."""

    def __init__(self, network, circuit, dt, peaks, correction):
        super().__init__(network, circuit, dt)
        self.peaks = peaks
        self.correction = correction
        self.changed = np.any(correction != 0, axis=1)
        self.clipped_steps = 0

    def vector(self):
        rates = self.state[0].numpy()
        self.clipped_steps += int(np.any((rates > self.peaks) & self.changed))
        return super().vector() + np.minimum(rates, self.peaks) @ self.correction


def steering_metrics(rows):
    """Measure turns after the first 0.25 s and at least 1 mm from the goal."""
    steps = [row for row in rows if row["time_s"] >= .25 and row.get("yaw_deg_s") is not None]
    distance = np.array([row["distance_mm"] for row in steps])
    yaw = np.array([row["yaw_deg_s"] for row in steps])
    bearing = np.array([row["goal_bearing_deg"] for row in steps], dtype=float)
    far = distance >= 1.
    # Only count changes between substantial turns. Reset on entry into the goal region.
    reversals, previous = 0, 0
    for outside, rate in zip(far, yaw, strict=True):
        if not outside:
            previous = 0
        elif abs(rate) >= 20:
            direction = np.sign(rate)
            reversals += int(previous * direction < 0)
            previous = direction
    span = round(.1 / DT_S)
    available = np.empty(0)
    if len(far) > span:
        changes = np.abs(wrap_degrees(bearing[span:] - bearing[:-span]))
        windows = np.lib.stride_tricks.sliding_window_view(far, span + 1).all(axis=1)
        available = changes[windows & np.isfinite(changes)]
    return dict(far_turn_reversals=reversals, far_time_s=DT_S * far.sum(),
                max_far_bearing_swing_100ms_deg=float(available.max()) if available.size else None)


def archived_controls(archive):
    groups = {}
    with (archive / "return_traces.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["readout"], int(row["initial_goal_bearing_deg"]), int(row["initial_error_deg"])
            for name in ("time_s", "distance_mm", "yaw_deg_s", "goal_bearing_deg", "x_mm", "y_mm"):
                row[name] = float(row[name]) if row[name] else None
            row["reached_goal"] = row["reached_goal"] == "True"
            groups.setdefault(key, []).append(row)
    expected = {(name, bearing, error) for name in ("original", "vdeltae_refit")
                for bearing in GOAL_BEARINGS for error in START_ERRORS}
    if groups.keys() != expected:
        raise ValueError("Archived controls do not contain the paired benchmark starts.")
    return groups


def return_summary(key, rows, clipped_steps=None):
    name, bearing, error = key
    return dict(readout=name, initial_goal_bearing_deg=bearing, initial_heading_error_deg=error,
                reached_goal=rows[-1]["reached_goal"], end_time_s=rows[-1]["time_s"],
                closest_approach_mm=min(row["distance_mm"] for row in rows),
                clipped_steps=clipped_steps, **steering_metrics(rows))


@torch.inference_mode()
def run(training, audit, archive, output, cap):
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("The cell cap must be positive and finite.")
    torch.set_num_threads(1)
    audit_record = verify_bundle(audit)
    audit_sha = digest(audit / "manifest.json")
    models, circuit, _, config, selection = load_selected_models(training)
    if audit_record["settings"]["checkpoint"] != selection["original"]:
        raise ValueError("The audit must use the selected checkpoint.")
    if archive is None:
        if "return_traces.csv" not in audit_record["artifacts"]:
            raise ValueError("This audit predates saved return traces. Supply --return-archive or rerun the audit.")
        controls = audit
        controls_sha = audit_sha
    else:
        archive_record = verify_bundle(archive)
        if (archive_record["settings"]["checkpoint"] != selection["original"]
                or archive_record["settings"]["audit_manifest_sha256"] != audit_sha
                or "return_traces.csv" not in archive_record["artifacts"]):
            raise ValueError("Archived controls must include verified traces for the same checkpoint and audit.")
        controls = archive
        controls_sha = digest(archive / "manifest.json")
    network = HomeVectorNetwork(circuit)
    network.load_state_dict(models["original"].state_dict())
    network.eval()
    dt = config["dt_s"]
    types = np.asarray(circuit.dynamic_types)
    output, manifest = begin(
        output, "home_vector_capped_readout_v1", cap_mm=cap, checkpoint=selection["original"],
        training=str(training), audit_manifest_sha256=audit_sha,
        return_archive_manifest_sha256=controls_sha, audit=str(audit),
        return_archive=str(controls), design=DESIGNS, analysis_sha256=digest(__file__),
    )
    try:
        _, _, train, train_target, train_original = replay(network, circuit, dt, DESIGNS["fit"])
        _, _, val, val_target, val_original = replay(network, circuit, dt, DESIGNS["validation"])
        time, headings, test, target, original = replay(network, circuit, dt, DESIGNS["test"])
        with np.load(audit / "heldout_replays.npz") as saved:
            np.testing.assert_array_equal(saved["original"], network.D.numpy())
            np.testing.assert_array_equal(saved["dynamic_ids"], circuit.dynamic_ids)
            np.testing.assert_array_equal(saved["intercept"], network.d.numpy())
            np.testing.assert_allclose(saved["rates"], test, atol=1e-6)
            uncapped = test @ saved["vdeltae_refit"].T + saved["intercept"]
        predictions = {"original": original, "vdeltae_refit": uncapped}
        val_predictions = {"original": val_original}
        corrections, coefficients = {}, []
        peaks = train.max(axis=(0, 1)).astype(float)
        for name, eligible in zip(ARMS, (types == "vDeltaE", np.ones(len(types), dtype=bool)), strict=True):
            correction = np.zeros((network.size, 2))
            correction[eligible] = fit_capped(train[..., eligible], train_target - train_original,
                                              peaks[eligible], cap)
            corrections[name] = correction
            predictions[name] = original + np.minimum(test, peaks) @ correction
            val_predictions[name] = val_original + np.minimum(val, peaks) @ correction
            realized = np.minimum(test, peaks)[..., None] * correction
            np.testing.assert_array_less(np.linalg.norm(realized, axis=-1), cap + 1e-9)
            for j, body in enumerate(circuit.dynamic_ids):
                coefficients.append(dict(readout=name, body_id=body, cell_type=types[j],
                                         peak_fit_rate=peaks[j], delta_x=correction[j, 0],
                                         delta_y=correction[j, 1], eligible=eligible[j],
                                         peak_correction_mm=peaks[j] * np.linalg.norm(correction[j]),
                                         test_clip_samples=int(np.sum(test[..., j] > peaks[j]))
                                         if np.any(correction[j]) else 0))
        csv_rows(output / "cell_caps.csv", coefficients)
        csv_rows(output / "heldout_scores.csv", list(score_rows(time, DESIGNS["test"], headings,
                                                              target, predictions)))
        val_headings = range(DESIGNS["validation"]["rotation"], 360, 60)
        csv_rows(output / "validation_scores.csv", list(score_rows(time, DESIGNS["validation"], val_headings,
                                                                 val_target, val_predictions)))
        np.savez_compressed(output / "corrections.npz", peak_fit_rates=peaks, body_ids=circuit.dynamic_ids,
                            **corrections)
        summaries = [return_summary(key, rows) for key, rows in archived_controls(controls).items()]
        traces = []
        print("Finished capped fits. Running matched closed-loop trials.", flush=True)
        for name, correction in corrections.items():
            estimate = CappedHomeEstimate(network, circuit, dt, peaks, correction)
            for bearing in GOAL_BEARINGS:
                estimate.state.zero_()
                estimate.advance(bearing + 180, GOAL_DISTANCE_MM / WALK_SPEED)
                outbound = estimate.state.clone()
                for error in START_ERRORS:
                    estimate.state = outbound.clone()
                    estimate.clipped_steps = 0
                    trial = walk_to_goal(bearing, error, home_estimate=estimate)
                    summaries.append(return_summary((name, bearing, error), trial, estimate.clipped_steps))
                    traces.extend(dict(readout=name, **row) for row in trial)
        csv_rows(output / "return_summary.csv", summaries)
        csv_rows(output / "capped_return_traces.csv", traces)
        finish(output, manifest)
    except Exception as error:
        fail(output, manifest, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--return-archive", type=Path, help="Control traces for an audit that predates saved traces")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap-mm", type=float, default=CAP_MM)
    args = parser.parse_args()
    run(args.training, args.audit, args.return_archive, args.output, args.cap_mm)


if __name__ == "__main__":
    main()
