"""Benchmark the published PFL3 model with exact heading and goal bearing."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..__main__ import begin, fail, finish
from ..data import write_json
from .reliable_evaluation import csv_rows


PAPER = "https://doi.org/10.1038/s41586-023-07006-3"
REFERENCE_CODE = "https://github.com/MaimonLab/Converting_allo_goal_to_ego_steering/blob/main/analysis/model.py"
# The authors' Fig. 4 convention shifts the Methods angles by 180 degrees.
GOAL_PREFERRED = np.arange(-15, -360, -30) + 180
LEFT_PREFERRED = np.array([67.5, 22.5, -22.5, -22.5, -67.5, -112.5,
                           -112.5, -157.5, 157.5, 157.5, 112.5, 67.5]) + 180
RIGHT_PREFERRED = np.array([-67.5, -112.5, -157.5, -157.5, 157.5, 112.5,
                            112.5, 67.5, 22.5, 22.5, -22.5, -67.5]) + 180
RATE_SCALE, SLOPE, BIAS, GOAL_WEIGHT = 29.2282, 2.1736, -0.7011, 0.6299

# Kinematic walker settings. The yaw gain is in degrees/s per unit of summed rate.
DT_S, WALK_SPEED, YAW_GAIN = 0.01, 1.0, 1.0
GOAL_DISTANCE_MM, ARRIVAL_RADIUS_MM, TIME_LIMIT_S = 4.0, 0.25, 20.0
GOAL_BEARINGS = (0, 45, 90, 135)
START_ERRORS = (-150, -90, -30, 0, 30, 90, 150)


def wrap_degrees(angle):
    return (angle + 180) % 360 - 180


def pfl3_rates(heading_deg, bearing_deg):
    """Return the 12 left and 12 right model rates for broadcastable angle inputs."""
    heading = np.asarray(heading_deg)[..., None]
    bearing = np.asarray(bearing_deg)[..., None]
    goal_drive = GOAL_WEIGHT * np.cos(np.deg2rad(bearing - GOAL_PREFERRED))
    rates = []
    for preferred in (LEFT_PREFERRED, RIGHT_PREFERRED):
        heading_drive = np.cos(np.deg2rad(heading - preferred))
        rates.append(RATE_SCALE * np.logaddexp(0, SLOPE * (heading_drive + goal_drive + BIAS)))
    return rates


def unit_vector(heading_deg):
    theta = np.deg2rad(heading_deg)
    return np.array([np.cos(theta), np.sin(theta)])


def walk_to_goal(goal_bearing_deg, initial_error_deg, dt=DT_S, *, home_estimate=None, steering_controller=None):
    """Feed true heading and the selected goal bearing to PFL3 at every step."""
    goal = GOAL_DISTANCE_MM * unit_vector(goal_bearing_deg)
    position = np.zeros(2)
    heading = wrap_degrees(goal_bearing_deg - initial_error_deg)
    rows = []
    max_steps = round(TIME_LIMIT_S / dt)
    for step in range(max_steps + 1):
        offset = goal - position
        distance = np.linalg.norm(offset)
        reached = distance <= ARRIVAL_RADIUS_MM
        row = {"initial_goal_bearing_deg": goal_bearing_deg, "initial_error_deg": initial_error_deg,
               "time_s": step * dt, "x_mm": position[0], "y_mm": position[1],
               "goal_x_mm": goal[0], "goal_y_mm": goal[1], "distance_mm": distance,
               "heading_deg": heading, "reached_goal": reached}
        if reached or step == max_steps:
            rows.append(row)
            break
        true_bearing = np.rad2deg(np.arctan2(offset[1], offset[0]))
        bearing = true_bearing
        if home_estimate is not None:
            vector = home_estimate.vector()
            bearing = np.rad2deg(np.arctan2(vector[1], vector[0])) if np.linalg.norm(vector) >= 1e-6 else None
            row.update(true_goal_bearing_deg=true_bearing, decoded_home_x_mm=vector[0],
                       decoded_home_y_mm=vector[1], bearing_error_deg=(
                           wrap_degrees(bearing - true_bearing) if bearing is not None else None
                       ))
        if steering_controller is not None:
            left_sum, right_sum, turn = steering_controller.step(heading, bearing, dt)
        elif bearing is None:
            left_sum = right_sum = None
            turn = 0.0
        else:
            left, right = pfl3_rates(heading, bearing)
            left_sum, right_sum = left.sum(), right.sum()
            turn = YAW_GAIN * (right_sum - left_sum)
        row.update(goal_bearing_deg=bearing, heading_error_deg=(
                       wrap_degrees(bearing - heading) if bearing is not None else None))
        if steering_controller is None:
            row.update(left_rate_hz=left_sum, right_rate_hz=right_sum)
        else:
            row.update(left_rate_model_units=left_sum, right_rate_model_units=right_sum)
        row["yaw_deg_s"] = turn
        rows.append(row)
        movement_heading = heading + dt * turn / 2
        position += dt * WALK_SPEED * unit_vector(movement_heading)
        if home_estimate is not None:
            home_estimate.advance(movement_heading, dt)
        heading = wrap_degrees(heading + dt * turn)
    return rows


def run(output):
    output, manifest = begin(output, "home_vector_pfl3_steering_v1",
                             paper=PAPER, reference_code=REFERENCE_CODE, dt_s=DT_S,
                             walk_speed_mm_s=WALK_SPEED, yaw_gain_deg_s_per_hz=YAW_GAIN,
                             goal_distance_mm=GOAL_DISTANCE_MM, arrival_radius_mm=ARRIVAL_RADIUS_MM,
                             time_limit_s=TIME_LIMIT_S, start_errors_deg=START_ERRORS,
                             initial_goal_bearings_deg=GOAL_BEARINGS)
    try:
        errors = np.arange(-180, 180.5, 0.5)
        left_cells, right_cells = pfl3_rates(-errors, 0)
        left, right = left_cells.sum(axis=-1), right_cells.sum(axis=-1)
        imbalance = right - left
        sweep = [{"heading_error_deg": error, "left_sum_hz": l, "right_sum_hz": r,
                  "right_minus_left_hz": delta}
                 for error, l, r, delta in zip(errors, left, right, imbalance, strict=True)]
        np.testing.assert_allclose(imbalance[errors == 0], 0, atol=1e-10)
        away_from_zeros = (np.abs(errors) >= 1) & (np.abs(errors) <= 179)
        np.testing.assert_array_equal(np.sign(imbalance[away_from_zeros]), np.sign(errors[away_from_zeros]))
        write_json(output / "sweep_summary.json", {
            "fixed_goal_bearing_deg": 0,
            "left_peak_heading_error_deg": errors[left.argmax()],
            "right_peak_heading_error_deg": errors[right.argmax()],
            "positive_imbalance_peak_heading_error_deg": errors[imbalance.argmax()],
            "published_comparison": "Figure 5d reports side-specific calcium activity peaks near ±70 degrees.",
        })
        csv_rows(output / "heading_sweep.csv", sweep)

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained")
        fig.get_layout_engine().set(wspace=0.14, w_pad=0.12)
        axes[0].plot(errors, left, label="Left PFL3")
        axes[0].plot(errors, right, label="Right PFL3")
        axes[0].set_ylabel("Summed model rate (Hz)")
        axes[0].legend()
        axes[1].plot(errors, imbalance, color="black")
        axes[1].axhline(0, color="gray", lw=0.8)
        axes[1].set_ylabel("Right − left (Hz)")
        for ax in axes[:2]:
            ax.set_xlabel("Heading error (°, positive clockwise)")
            ax.grid(alpha=0.2)
        traces, summary = [], []
        for goal_bearing in GOAL_BEARINGS:
            for error in START_ERRORS:
                rows = walk_to_goal(goal_bearing, error)
                traces.extend(rows)
                summary.append({
                    "initial_goal_bearing_deg": goal_bearing, "initial_error_deg": error,
                    "initial_yaw_deg_s": rows[0]["yaw_deg_s"],
                    "closest_approach_mm": min(row["distance_mm"] for row in rows),
                    "reached_goal": rows[-1]["reached_goal"], "end_time_s": rows[-1]["time_s"],
                })
                if goal_bearing == 0:
                    axes[2].plot([row["x_mm"] for row in rows], [row["y_mm"] for row in rows],
                                 label=f"{error:+}°")
        axes[2].add_patch(plt.Circle((GOAL_DISTANCE_MM, 0), ARRIVAL_RADIUS_MM, fill=False, color="black"))
        axes[2].set(xlabel="x (mm)", ylabel="y (mm)", title="Fixed goal, 0° starting bearing")
        axes[2].set_aspect("equal")
        axes[2].invert_yaxis()
        axes[2].legend(title="Initial error", ncols=4, fontsize="small",
                       loc="upper center", bbox_to_anchor=(0.5, -0.28))
        fig.savefig(output / "ideal_steering.png", dpi=150)
        plt.close(fig)
        csv_rows(output / "walker_traces.csv", traces)
        csv_rows(output / "walker_summary.csv", summary)
        finish(output, manifest)
    except Exception as error:
        fail(output, manifest, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
