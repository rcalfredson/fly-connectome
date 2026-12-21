"""Compare exact and frozen-decoder goal bearings in the same PFL3 walker."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..__main__ import begin, fail, finish
from ..data import Circuit, digest, encode, verify_bundle
from ..model import HomeVectorNetwork, recurrent_block
from ..resume import scheduled_checkpoint_name
from .pfl3_steering import (
    ARRIVAL_RADIUS_MM, DT_S, GOAL_BEARINGS, GOAL_DISTANCE_MM, START_ERRORS,
    TIME_LIMIT_S, WALK_SPEED, YAW_GAIN, unit_vector, walk_to_goal,
)
from .reliable_evaluation import csv_rows
from .sugar_retrained_loops import load_selected_models


class FrozenHomeEstimate:
    """Carry the checkpoint state forward using only the walker's motion."""

    def __init__(self, network, circuit, dt):
        self.network = network
        self.circuit = circuit
        self.dt = dt
        self.state = network.d.new_zeros((1, network.size))
        weights = network.weights()
        self.input_weights = weights[:network.input_size]
        self.recurrent_weights = weights[network.input_size:]
        self.bias = network.bias[network.type_index]
        self.alpha = -torch.expm1(-dt / network.tau[network.type_index])

    def vector(self):
        vector = self.state @ self.network.D.T + self.network.d
        if not torch.isfinite(vector).all():
            raise ValueError("Nonfinite home-vector estimate.")
        return vector[0].numpy()

    def advance(self, heading, duration):
        steps = round(duration / self.dt)
        if steps < 1 or not np.isclose(steps * self.dt, duration, rtol=0, atol=1e-10):
            raise ValueError("Movement duration must align with the checkpoint timestep.")
        inputs = self.state.new_tensor(encode(self.circuit, [[heading, WALK_SPEED, 0]]))
        drive = inputs @ self.input_weights
        self.state, _ = recurrent_block(
            self.state, drive.expand(steps, -1, -1), self.recurrent_weights, self.bias, self.alpha
        )


def plot_returns(output, bearing, examples):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), sharex=True, sharey=True, layout="constrained")
    goal = GOAL_DISTANCE_MM * unit_vector(bearing)
    for (condition, trials), ax in zip(examples.items(), axes, strict=True):
        for error, rows in trials:
            ax.plot([row["x_mm"] for row in rows], [row["y_mm"] for row in rows], label=f"{error:+}°")
            ax.scatter(rows[-1]["x_mm"], rows[-1]["y_mm"], color=ax.lines[-1].get_color(), s=12)
        ax.add_patch(plt.Circle(goal, ARRIVAL_RADIUS_MM, fill=False, color="black"))
        ax.set_title(f"{condition.capitalize()} bearing")
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("y (mm)")
    axes[0].invert_yaxis()
    axes[1].legend(title="Initial heading error", fontsize="small", ncols=1,
                   loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.supxlabel("x (mm)")
    fig.suptitle(f"PFL3 return to a goal initially at {bearing}°")
    filename = "bearing_comparison.png" if bearing == 0 else f"bearing_comparison_{bearing}deg.png"
    fig.savefig(output / filename, dpi=150, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def load_return_network(training, checkpoint_update=None):
    training = Path(training)
    manifest = verify_bundle(training)
    if manifest["kind"] == "home_vector_training_v1":
        if manifest["settings"]["benchmark"]:
            raise ValueError("Require a selected checkpoint from home-vector training.")
        if checkpoint_update is not None and checkpoint_update < 1:
            raise ValueError("Checkpoint update must be positive.")
        name = "best.pt" if checkpoint_update is None else scheduled_checkpoint_name(checkpoint_update)
        if name not in manifest["artifacts"]:
            raise ValueError(f"Training bundle does not contain a verified {name}.")
        circuit = Circuit(**json.loads((training / "circuit.json").read_text()))
        config = json.loads((training / "training_config.json").read_text())
        path = training / name
        checkpoint = torch.load(path, weights_only=False, map_location="cpu")
        if checkpoint_update is not None and checkpoint["update"] != checkpoint_update:
            raise ValueError("The saved checkpoint update differs from the requested update.")
        selection = dict(update=checkpoint["update"], checkpoint_sha256=digest(path))
        network = HomeVectorNetwork(circuit, recurrence=manifest["settings"]["recurrence"])
        network.load_state_dict(checkpoint["model"])
        return network, circuit, config["dt_s"], selection
    if checkpoint_update is not None:
        raise ValueError("Saved update selection requires a home-vector training bundle.")
    models, circuit, _, config, selection = load_selected_models(training)
    network = HomeVectorNetwork(circuit)
    network.load_state_dict(models["original"].state_dict())
    return network, circuit, config["dt_s"], selection["original"]


def return_trials(network, circuit, dt, bearings, heading_errors, *, steering_factory=None):
    """Yield paired exact and decoded walks from each prescribed start."""
    estimate = FrozenHomeEstimate(network, circuit, dt)
    outbound_s = GOAL_DISTANCE_MM / WALK_SPEED
    for bearing in bearings:
        estimate.state.zero_()
        estimate.advance(bearing + 180, outbound_s)
        outbound_state = estimate.state.clone()
        outbound_input = encode(circuit, [[bearing + 180, WALK_SPEED, 0]])
        replay_input = outbound_state.new_tensor(outbound_input).expand(1, round(outbound_s / dt) + 1, -1)
        _, replay_rates = network(replay_input, dt)
        torch.testing.assert_close(outbound_state, replay_rates[:, -1], atol=1e-5, rtol=1e-5)
        for error in heading_errors:
            estimate.state = outbound_state.clone()
            exact_controller = steering_factory() if steering_factory is not None else None
            decoded_controller = steering_factory() if steering_factory is not None else None
            yield bearing, error, {
                "exact": walk_to_goal(bearing, error, steering_controller=exact_controller),
                "decoded": walk_to_goal(bearing, error, home_estimate=estimate, steering_controller=decoded_controller),
            }


@torch.inference_mode()
def run(training, output, checkpoint_update=None, bearings=GOAL_BEARINGS, heading_errors=START_ERRORS):
    network, circuit, dt, selection = load_return_network(training, checkpoint_update)
    network.eval()
    torch.set_num_threads(1)
    outbound_s = GOAL_DISTANCE_MM / WALK_SPEED
    output, manifest = begin(output, "home_vector_pfl3_decoded_return_v1",
                             training=str(training), checkpoint=selection,
                             neural_dt_s=dt, walker_dt_s=DT_S, outbound_s=outbound_s,
                             walk_speed_mm_s=WALK_SPEED, yaw_gain_deg_s_per_hz=YAW_GAIN,
                             goal_distance_mm=GOAL_DISTANCE_MM, arrival_radius_mm=ARRIVAL_RADIUS_MM,
                             time_limit_s=TIME_LIMIT_S, initial_goal_bearings_deg=bearings,
                             start_errors_deg=heading_errors, heading_source="simulator",
                             handoff="Instantaneous heading assignment at return onset.",
                             undefined_bearing="Zero yaw and continued forward walking below 1e-6 mm.")
    try:
        traces, summary = [], []
        examples = {bearing: {"exact": [], "decoded": []} for bearing in bearings}
        for bearing, error, walks in return_trials(network, circuit, dt, bearings, heading_errors):
            for condition, rows in walks.items():
                traces.extend({"bearing_source": condition, **row} for row in rows)
                first, last = rows[0], rows[-1]
                summary.append({
                    "bearing_source": condition, "initial_goal_bearing_deg": bearing,
                    "initial_heading_error_deg": error, "initial_supplied_bearing_deg": first["goal_bearing_deg"],
                    "initial_bearing_error_deg": first.get("bearing_error_deg", 0),
                    "initial_yaw_deg_s": first["yaw_deg_s"],
                    "closest_approach_mm": min(row["distance_mm"] for row in rows),
                    "reached_goal": last["reached_goal"], "end_time_s": last["time_s"],
                })
                examples[bearing][condition].append((error, rows))
        csv_rows(output / "return_traces.csv", traces)
        csv_rows(output / "return_summary.csv", summary)
        for bearing, trials in examples.items():
            plot_returns(output, bearing, trials)
        finish(output, manifest)
    except Exception as error:
        fail(output, manifest, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--checkpoint-update", type=int, help="Evaluate a numbered checkpoint saved during training.")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    run(args.training, args.output, args.checkpoint_update)


if __name__ == "__main__":
    main()
