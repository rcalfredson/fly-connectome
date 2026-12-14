"""Build matched square replays and trajectory-only predictions for hDeltaG."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..data import Circuit, digest, encode, sample_protocol, write_json


SHARED_START_S = 4.0
END_S = 10.0
HEADINGS_DEG = (45, 135, 225, 315)
LEAK_TIMES_S = (2, 5, 10, 15)
DELAYS_S = (0.5, 1, 2, 4)
CONTINUATION_SPEEDS = {"straight": 0.25, "pause": 0.0}


def protocols(heading, continuation="straight"):
    """Walk the same square in either direction, or wait at its origin."""
    suffix = [[SHARED_START_S, heading, CONTINUATION_SPEEDS[continuation], 0],
              [END_S, heading, 0, 0]]
    result = {"wait": [[0, heading, 0, 0]] + suffix}
    for name, turns in (
        ("clockwise", (0, 90, 180, 270)),
        ("counterclockwise", (90, 0, 270, 180)),
    ):
        history = [[time, (heading + turn) % 360, 1, 0] for time, turn in enumerate(turns)]
        result[name] = history + suffix
    return result


def leaky_displacement(velocity, dt, tau):
    """Integrate held world velocity with exponential leak and zero initial state."""
    decay = np.exp(-dt / tau)
    gain = -tau * np.expm1(-dt / tau)
    displacement = np.zeros((len(velocity) + 1, 2))
    for step, movement in enumerate(velocity):
        displacement[step + 1] = decay * displacement[step] + gain * movement
    return displacement


def direction(vector):
    if np.linalg.norm(vector) <= 1e-10:
        return None
    return float(np.rad2deg(np.arctan2(vector[1], vector[0])) % 360)


def prediction_rows(heading, paths, circuit, dt):
    shared_start = round(SHARED_START_S / dt)
    samples = {name: sample_protocol(path, dt) for name, path in paths.items()}
    wait_controls, wait_target = samples["wait"]
    wait_pfn = encode(circuit, wait_controls[shared_start:])
    for name, (controls, target) in samples.items():
        np.testing.assert_array_equal(controls[shared_start:], wait_controls[shared_start:],
                                      err_msg=f"{name} has different shared movement")
        np.testing.assert_array_equal(encode(circuit, controls[shared_start:]), wait_pfn,
                                      err_msg=f"{name} has different shared PFN inputs")
        np.testing.assert_allclose(target[shared_start:], wait_target[shared_start:],
                                   atol=1e-10, rtol=0, err_msg=f"{name} has a different true home vector")

        # sample_protocol already integrates the task's world velocity with a minus sign.
        velocity = -np.diff(target, axis=0) / dt
        leaks = {tau: leaky_displacement(velocity, dt, tau) for tau in LEAK_TIMES_S}
        sample_stride = round(0.1 / dt)
        for step in range(shared_start, len(target), sample_stride):
            yield {
                "heading_deg": heading,
                "history": name,
                "shared_time_s": round((step - shared_start) * dt, 9),
                "true_home_x_mm": target[step, 0],
                "true_home_y_mm": target[step, 1],
                **{f"leak_{tau}s_{axis}_mm": vector[step, index]
                   for tau, vector in leaks.items() for index, axis in enumerate(("x", "y"))},
                **{f"leak_{tau}s_direction_deg": direction(vector[step])
                   for tau, vector in leaks.items()},
                **{f"delay_{delay:g}s_direction_deg": direction(velocity[step - round(delay / dt)])
                   for delay in DELAYS_S},
            }


def setup(training, output, continuation="straight"):
    circuit_path = training / "circuit.json"
    config_path = training / "training_config.json"
    circuit = Circuit(**json.loads(circuit_path.read_text()))
    dt = json.loads(config_path.read_text())["dt_s"]
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Require a positive finite simulation step.")
    boundaries = np.array([0.1, 1, SHARED_START_S, END_S, *DELAYS_S]) / dt
    if not np.allclose(boundaries, np.round(boundaries), atol=1e-7, rtol=0):
        raise ValueError("Replay timings must fall on the archived simulation grid.")

    families = {heading: protocols(heading, continuation) for heading in HEADINGS_DEG}
    rows = [row for heading, paths in families.items() for row in prediction_rows(heading, paths, circuit, dt)]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "design.json", {
        "input_sha256": {str(path): digest(path) for path in (circuit_path, config_path)},
        "script_sha256": digest(__file__),
        "dt_s": dt,
        "shared_start_s": SHARED_START_S,
        "continuation": continuation,
        "protocol_fields": ["time_s", "heading_deg", "forward_mm_s", "right_mm_s"],
        "protocols_by_heading_deg": families,
        "leak_times_s": LEAK_TIMES_S,
        "delays_s": DELAYS_S,
        "convention": "Leak predicts outward displacement. Exact home points toward the origin. "
                      "Both direction columns use world angles with positive y down. "
                      "A delay has no direction when its sampled velocity is zero.",
    })
    with (output / "trajectory_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True, help="Archive with circuit and simulation step")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--continuation", choices=CONTINUATION_SPEEDS, default="straight")
    args = parser.parse_args()
    setup(args.training, args.output, args.continuation)


if __name__ == "__main__":
    main()
