"""Compare exact-bearing closed-loop returns using dynamical MaleCNS PFL3 steering."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..__main__ import begin, fail, finish
from ..data import Circuit, digest, verify_bundle
from ..model import HomeVectorNetwork, recurrent_block
from . import pfl3_neural_steering as neural
from . import pfl3_steering as walker
from .pfl3_checkpoint_confirmation import CONFIRMATION_STARTS
from . import pfl3_decoded_return as decoded


class NeuralSteeringController:
    """Carry PFL3 state across walker steps under the shared rate equation."""

    def __init__(self, network, inputs, scheme, neural_dt, settle_s, yaw_gain):
        self.network = network
        self.prescription = neural.prescription_parameters(inputs, scheme)
        self.neural_dt = neural_dt
        self.settle_s = settle_s
        self.yaw_gain = yaw_gain
        self.state = None
        weights = network.weights()
        self.input_weights = weights[:network.input_size]
        self.recurrent_weights = weights[network.input_size:]
        self.bias = network.bias[network.type_index]
        self.alpha = -torch.expm1(-neural_dt / network.tau[network.type_index])

    def drive(self, heading, bearing):
        rates = neural.prescribed_rates(heading, 0. if bearing is None else bearing, *self.prescription)
        if bearing is None:
            rates[self.prescription[2]] = 0.
        return self.input_weights.new_tensor(rates).unsqueeze(0) @ self.input_weights

    def advance(self, drive, duration):
        steps = round(duration / self.neural_dt)
        if steps < 1 or not np.isclose(steps * self.neural_dt, duration, rtol=0, atol=1e-12):
            raise ValueError("Walker step or settling time must align with the neural timestep.")
        self.state, _ = recurrent_block(self.state, drive.expand(steps, -1, -1),
                                        self.recurrent_weights, self.bias, self.alpha)

    @torch.inference_mode()
    def step(self, heading, bearing, dt):
        drive = self.drive(heading, bearing)
        if self.state is None:
            self.state = drive.new_zeros((1, self.network.size))
            self.advance(drive, self.settle_s)
        # Read the state at the beginning of the walker step. Hold the current
        # inputs while advancing the neural state for the next step.
        left = float(self.state[0, :12].sum())
        right = float(self.state[0, 12:].sum())
        self.advance(drive, dt)
        turn = 0. if bearing is None else self.yaw_gain * (right - left)
        return left, right, turn


def load_benchmark(source, manifest):
    circuit = Circuit(**json.loads((source / "circuit.json").read_text()))
    inputs = pd.read_csv(source / "prescribed_inputs.csv", index_col=0)
    targets = pd.read_csv(source / "pfl3_targets.csv", index_col=0)
    edges = pd.read_csv(source / "steering_edges.csv")
    if (manifest["kind"] != "home_vector_pfl3_neural_steering_v1"
            or manifest["settings"]["recurrence"] or inputs.index.tolist() != circuit.input_ids
            or targets.index.tolist() != circuit.dynamic_ids or circuit.dynamic_types != ["PFL3"] * 24
            or targets.lal_output_side.tolist() != ["L"] * 12 + ["R"] * 12
            or len(edges) != len(circuit.edges)):
        raise ValueError("Require the verified feedforward PFL3 benchmark in its recorded cell order.")
    for e, row in zip(circuit.edges, edges.itertuples(index=False), strict=True):
        if (circuit.input_ids[e["pre"]] != row.bodyId_pre or circuit.dynamic_ids[e["post"]] != row.bodyId_post
                or e["contacts"] != row.contacts or e["source_type"] != row.source_type
                or not np.isclose(e["denominator"], row.denominator, rtol=1e-12, atol=0)
                or row.sign != (-1 if row.source_type == "Delta7" else 1)):
            raise ValueError("Steering edge table differs from the saved circuit.")
    network = HomeVectorNetwork(circuit, dtype=torch.float64, recurrence=False).eval()
    with torch.no_grad():
        network.a_initial.copy_(torch.tensor(edges.sign.to_numpy(), dtype=network.a.dtype))
        network.tau.fill_(manifest["settings"]["tau_s"])
    return network, inputs


@torch.inference_mode()
def calibrate(network, inputs, sweep, reference, scheme, bias, delta_gain):
    """Match RMS turning amplitude on the already-completed open-loop grid."""
    selected = sweep.loc[sweep.scheme.eq(scheme) & sweep.bias.eq(bias) & sweep.delta_gain.eq(delta_gain)]
    keys = ["goal_bearing_deg", "heading_error_deg"]
    expected = pd.MultiIndex.from_product([neural.GOALS, neural.ERRORS], names=keys)
    if (selected.duplicated(keys).any() or reference.duplicated(keys).any()
            or set(map(tuple, selected[keys].to_numpy())) != set(expected)
            or set(map(tuple, reference[keys].to_numpy())) != set(expected)):
        raise ValueError("Require a complete, matching open-loop calibration grid.")
    selected = selected.set_index(keys).loc[expected].reset_index()
    reference = reference.set_index(keys).loc[expected]
    rates, _ = neural.evaluate(network, inputs, selected.heading_deg.to_numpy(),
                               selected.goal_bearing_deg.to_numpy(), scheme, bias, delta_gain)
    imbalance = rates[:, 12:].sum(axis=1) - rates[:, :12].sum(axis=1)
    np.testing.assert_allclose(imbalance, selected.right_minus_left, atol=1e-10, rtol=1e-10)
    model_rms = float(np.sqrt(np.mean(imbalance ** 2)))
    reference_rms = float(np.sqrt(np.mean(reference.right_minus_left.to_numpy() ** 2))) * walker.YAW_GAIN
    if not np.isfinite(model_rms) or model_rms <= 0 or not np.isfinite(reference_rms) or reference_rms <= 0:
        raise ValueError("The open-loop imbalance must have a finite, positive RMS.")
    return dict(scheme=scheme, bias=bias, delta_gain=delta_gain, model_imbalance_rms=model_rms,
                reference_yaw_rms_deg_s=reference_rms, yaw_gain_deg_s_per_model_unit=reference_rms / model_rms)


def summarize(condition, suite, bearing, error, rows, reference):
    last = rows[-1]
    arrived = bool(last["reached_goal"])
    bearing_errors = [abs(row["bearing_error_deg"]) for row in rows if row.get("bearing_error_deg") is not None]
    return dict(condition=condition, suite=suite, bearing_deg=bearing, heading_error_deg=error,
                arrived=arrived, closest_approach_mm=min(row["distance_mm"] for row in rows),
                distance_walked_mm=last["time_s"] * walker.WALK_SPEED,
                exact_distance_walked_mm=reference[-1]["time_s"] * walker.WALK_SPEED,
                distance_ratio=last["time_s"] / reference[-1]["time_s"],
                initial_yaw_deg_s=rows[0]["yaw_deg_s"],
                initial_supplied_bearing_deg=rows[0]["goal_bearing_deg"],
                initial_bearing_error_deg=rows[0].get("bearing_error_deg", 0.),
                median_abs_bearing_error_deg=np.median(bearing_errors) if bearing_errors else None)


def exact_or_decoded_trials(bearings, errors, home, steering_factory=None):
    if home is not None:
        yield from decoded.return_trials(*home, bearings, errors, steering_factory=steering_factory)
    else:
        for bearing in bearings:
            for error in errors:
                controller = steering_factory() if steering_factory is not None else None
                yield bearing, error, {"exact": walker.walk_to_goal(bearing, error, steering_controller=controller)}


def plot_returns(output, tracks, conditions):
    fig, axes = plt.subplots(len(walker.GOAL_BEARINGS), len(conditions),
                             figsize=(4.0 * len(conditions), 3.1 * len(walker.GOAL_BEARINGS)),
                             squeeze=False, layout="constrained")
    colors = plt.get_cmap("tab10").colors
    for i, bearing in enumerate(walker.GOAL_BEARINGS):
        goal = walker.GOAL_DISTANCE_MM * walker.unit_vector(bearing)
        paths = [tracks["original", name, bearing, error] for name in conditions for error in walker.START_ERRORS]
        xy = np.array([(r["x_mm"], r["y_mm"]) for path in paths for r in path])
        low = np.minimum(xy.min(axis=0), goal - walker.ARRIVAL_RADIUS_MM) - .3
        high = np.maximum(xy.max(axis=0), goal + walker.ARRIVAL_RADIUS_MM) + .3
        for ax, name in zip(axes[i], conditions, strict=True):
            arrivals = 0
            for error, color in zip(walker.START_ERRORS, colors):
                rows = tracks["original", name, bearing, error]
                reached = bool(rows[-1]["reached_goal"])
                arrivals += reached
                ax.plot([r["x_mm"] for r in rows], [r["y_mm"] for r in rows], color=color,
                        label=f"{error:+}°", lw=1, ls="-" if reached else "--")
                ax.scatter(rows[-1]["x_mm"], rows[-1]["y_mm"], color=color, s=12, marker="o" if reached else "x")
            ax.scatter(0, 0, marker="s", color="black", s=18)
            ax.add_patch(plt.Circle(goal, walker.ARRIVAL_RADIUS_MM, fill=False, color="black"))
            bearing_source = "decoded" if name.endswith(" decoded") else "exact"
            controller_name = name.removesuffix(" decoded")
            ax.set(xlim=(low[0], high[0]), ylim=(high[1], low[1]), aspect="equal",
                   title=f"{controller_name} · {bearing_source}\n{bearing:g}° initial goal · {arrivals}/7")
            ax.grid(alpha=.18)
    axes[-1, 0].legend(title="Initial heading error", fontsize=7, ncols=2, frameon=False)
    fig.supxlabel("x (mm)")
    fig.supylabel("y (mm)")
    fig.savefig(output / "pfl3_neural_return_comparison.png", dpi=160)
    plt.close(fig)


def run(source, output, scheme="spatial", biases=(-1.,), delta_gain=1., training=None, checkpoint_update=None):
    source = Path(source).resolve()
    source_sha = digest(source / "manifest.json")
    manifest = verify_bundle(source)
    settings = manifest["settings"]
    if (scheme not in settings["schemes"] or not biases or len(set(biases)) != len(biases)
            or not set(biases) <= set(settings["biases"]) or delta_gain not in settings["delta_gains"]):
        raise ValueError("Select configurations already evaluated on the open-loop benchmark.")
    if (settings["dt_s"], settings["tau_s"], settings["settle_s"]) != (neural.DT_S, neural.TAU_S, neural.SETTLE_S):
        raise ValueError("The saved benchmark must match the current neural rate settings.")
    torch.set_num_threads(1)
    network, inputs = load_benchmark(source, manifest)
    home = None
    checkpoint = {}
    if checkpoint_update is not None and training is None:
        raise ValueError("A numbered checkpoint requires a home-vector training run.")
    if training is not None:
        training = Path(training).resolve()
        training_sha = digest(training / "manifest.json")
        home_network, home_circuit, home_dt, selection = decoded.load_return_network(training, checkpoint_update)
        home_network.eval()
        home = home_network, home_circuit, home_dt
        checkpoint = dict(home_training=str(training), home_training_manifest_sha256=training_sha,
                          home_checkpoint=selection, home_neural_dt_s=home_dt,
                          outbound_s=walker.GOAL_DISTANCE_MM / walker.WALK_SPEED,
                          handoff="instantaneous heading assignment; frozen home state during steering pre-settling",
                          undefined_bearing="zero FC2 activity and zero yaw below 1e-6 mm")
    sweep = pd.read_csv(source / "steering_sweep.csv")
    reference = pd.read_csv(source / "published_reference.csv")
    suites = {"original": (walker.GOAL_BEARINGS, walker.START_ERRORS), "comparison": CONFIRMATION_STARTS}
    output, record = begin(output, "home_vector_pfl3_neural_return_v1", benchmark=str(source),
                           benchmark_manifest_sha256=source_sha, scheme=scheme, biases=biases, delta_gain=delta_gain,
                           suites=suites, walker_dt_s=walker.DT_S, neural_dt_s=neural.DT_S,
                           settle_s=neural.SETTLE_S, time_limit_s=walker.TIME_LIMIT_S,
                           walk_speed_mm_s=walker.WALK_SPEED, goal_distance_mm=walker.GOAL_DISTANCE_MM,
                           arrival_radius_mm=walker.ARRIVAL_RADIUS_MM,
                           calibration="RMS match to published yaw on frozen open-loop grid", **checkpoint)
    record["analysis_sha256"] = {Path(file).name: digest(file) for file in (__file__, neural.__file__, walker.__file__, decoded.__file__)}
    tracks, summaries, calibrations = {}, [], []
    conditions = ["Published"] + (["Published decoded"] if home is not None else [])
    try:
        with torch.inference_mode():
            for suite, (bearings, errors) in suites.items():
                for bearing, error, walks in exact_or_decoded_trials(bearings, errors, home):
                    reference_rows = walks["exact"]
                    if not reference_rows[-1]["reached_goal"]:
                        raise ValueError("Published reference failed a benchmark return.")
                    for bearing_source, rows in walks.items():
                        name = "Published" if bearing_source == "exact" else "Published decoded"
                        tracks[suite, name, bearing, error] = rows
                        summaries.append(summarize(name, suite, bearing, error, rows, reference_rows))
        for bias in biases:
            name = f"PFL3 bias {bias:g}"
            conditions.append(name)
            if home is not None:
                conditions.append(f"{name} decoded")
            calibration = calibrate(network, inputs, sweep, reference, scheme, bias, delta_gain)
            calibrations.append(dict(condition=name, **calibration))
            def steering_factory():
                return NeuralSteeringController(network, inputs, scheme, neural.DT_S,
                                                 neural.SETTLE_S, calibration["yaw_gain_deg_s_per_model_unit"])

            with torch.inference_mode():
                for suite, (bearings, errors) in suites.items():
                    for bearing, error, walks in exact_or_decoded_trials(bearings, errors, home, steering_factory):
                        for bearing_source, rows in walks.items():
                            condition = name if bearing_source == "exact" else f"{name} decoded"
                            tracks[suite, condition, bearing, error] = rows
                            summaries.append(summarize(condition, suite, bearing, error, rows,
                                                       tracks[suite, "Published", bearing, error]))
        pd.DataFrame(calibrations).to_csv(output / "yaw_calibration.csv", index=False)
        trials = pd.DataFrame(summaries)
        trials.to_csv(output / "return_trials.csv", index=False)
        summary = []
        for (suite, condition), group in trials.groupby(["suite", "condition"], sort=False):
            good = group.loc[group.arrived]
            summary.append(dict(suite=suite, condition=condition, arrivals=len(good), starts=len(group),
                                median_success_distance_ratio=good.distance_ratio.median(),
                                near_direct=int(good.distance_ratio.lt(1.1).sum()),
                                circuitous=int(good.distance_ratio.ge(1.5).sum()),
                                mean_failed_closest_mm=group.loc[~group.arrived, "closest_approach_mm"].mean(),
                                worst_bearing_arrivals=group.groupby("bearing_deg").arrived.sum().min()))
        pd.DataFrame(summary).to_csv(output / "return_summary.csv", index=False)
        trial_frames = [pd.DataFrame(rows).assign(suite=suite, condition=name) for (suite, name, _, _), rows in tracks.items()]
        pd.concat(trial_frames, ignore_index=True).to_csv(output / "return_traces.csv", index=False)
        plot_returns(output, tracks, conditions)
        verify_bundle(source)
        if digest(source / "manifest.json") != source_sha:
            raise ValueError("Open-loop benchmark changed during the experiment.")
        if training is not None:
            verify_bundle(training)
            if digest(training / "manifest.json") != training_sha:
                raise ValueError("Home-vector training bundle changed during the experiment.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scheme", choices=("spatial", "projection"), default="spatial")
    parser.add_argument("--biases", type=float, nargs="+", default=(-1.,))
    parser.add_argument("--delta-gain", type=float, default=1.)
    parser.add_argument("--training", type=Path, help="Frozen home-vector checkpoint for matched decoded-bearing returns.")
    parser.add_argument("--checkpoint-update", type=int)
    args = parser.parse_args()
    run(args.benchmark, args.output, args.scheme, args.biases, args.delta_gain, args.training, args.checkpoint_update)


if __name__ == "__main__":
    main()
