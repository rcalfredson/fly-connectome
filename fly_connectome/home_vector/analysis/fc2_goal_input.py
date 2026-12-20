"""Construct and evaluate provisional FC2 goal-bearing input prescriptions."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from ..__main__ import begin, fail, finish
from ..data import digest, verify_bundle
from . import pfl3_steering
from .pfl3_steering import GOAL_PREFERRED, LEFT_PREFERRED, RIGHT_PREFERRED, wrap_degrees


def circular_phase(vectors):
    return wrap_degrees(np.rad2deg(np.angle(vectors)))


def align_pairs(pairs, heading):
    """Compare anatomical orderings against the published heading preferences."""
    candidates = []
    fits = []
    reference = np.r_[LEFT_PREFERRED, RIGHT_PREFERRED]
    for ordering, columns in (("annotation", ["left_column", "mean_fc2_input_x_um"]),
                              ("native_x", ["mean_x_rank"])):
        ordered = pairs.sort_values(columns)
        for reverse in (False, True):
            cells = ordered.iloc[::-1] if reverse else ordered
            ids = np.r_[cells.left_body, cells.right_body]
            observed = heading.loc[ids, "combined_drive_peak_deg"].to_numpy()
            differences = wrap_degrees(observed - reference)
            rotation = circular_phase(np.exp(1j * np.deg2rad(differences)).mean())
            error = wrap_degrees(differences - rotation)
            score = dict(ordering=ordering, reverse=reverse, rotation_deg=rotation,
                         heading_rmse_deg=np.sqrt(np.mean(error ** 2)))
            fits.append(score)
            candidates.append((score, cells.copy()))
    fit, chosen = min(candidates, key=lambda item: item[0]["heading_rmse_deg"])
    chosen.insert(0, "published_column", np.arange(1, 13))
    chosen["goal_preferred_deg"] = wrap_degrees(GOAL_PREFERRED + fit["rotation_deg"])
    for side, reference_angles in (("left", LEFT_PREFERRED), ("right", RIGHT_PREFERRED)):
        chosen[f"{side}_published_heading_deg"] = wrap_degrees(reference_angles + fit["rotation_deg"])
        chosen[f"{side}_anatomical_heading_deg"] = heading.loc[chosen[f"{side}_body"], "combined_drive_peak_deg"].to_numpy()
    return pd.DataFrame(fits), chosen


def spatial_preferences(goal, pairs):
    """Assign by annotated column; subdivided columns use independent output x."""
    preferred = pd.Series(index=goal.index, dtype=float)
    for column, cells in goal.groupby("fb_column"):
        sectors = pairs.loc[pairs.left_column.eq(column)].sort_values("mean_fc2_input_x_um")
        if len(sectors) == 1:
            preferred.loc[cells.index] = sectors.goal_preferred_deg.iloc[0]
        elif len(sectors) == 2:
            x = sectors.mean_fc2_input_x_um.to_numpy()
            if x[1] <= x[0]:
                raise ValueError(f"Functional pairs have indistinguishable x centers in C{column}.")
            start, end = sectors.goal_preferred_deg.to_numpy()
            fraction = np.clip((cells.fb_output_x_um - x[0]) / (x[1] - x[0]), 0, 1)
            preferred.loc[cells.index] = wrap_degrees(start + fraction * wrap_degrees(end - start))
        else:
            raise ValueError(f"Unexpected number of functional pairs for C{column}.")
    return preferred


def calculate(survey, column_audit, pb_audit, output):
    pairs = pd.read_csv(column_audit / "pfl3_profile_matched_pairs.csv")
    heading = pd.read_csv(pb_audit / "target_heading_predictions.csv").set_index("bodyId")
    goal = pd.read_csv(column_audit / "fc2_spatial_centers.csv").set_index("bodyId")
    matrix = pd.read_csv(survey / "goal_to_pfl3_matrix.csv", index_col=0)
    matrix.columns = matrix.columns.astype(int)
    if (len(pairs) != 12 or not pairs.left_column.eq(pairs.right_column).all()
            or set(np.r_[pairs.left_body, pairs.right_body]) != set(matrix.columns)
            or len(set(np.r_[pairs.left_body, pairs.right_body])) != 24
            or set(goal.index) != set(matrix.index)):
        raise ValueError("Require all twelve verified PFL3 pairs and the full FC2 population.")
    fits, pairs = align_pairs(pairs, heading)
    fits.to_csv(output / "heading_alignment_candidates.csv", index=False)
    pairs.to_csv(output / "pfl3_goal_angles.csv", index=False)
    targets = pd.concat([pairs.set_index(f"{side}_body").goal_preferred_deg for side in ("left", "right")])
    matrix = matrix.loc[goal.index, targets.index]
    # A connectivity-based alternative uses the circular mean of all target
    # angles, weighted by measured FC2 output contacts. No response is fitted.
    target_vectors = np.exp(1j * np.deg2rad(targets.to_numpy()))
    output_vectors = matrix.to_numpy() @ target_vectors
    if np.any(np.abs(output_vectors) < 1e-12):
        raise ValueError("A source FC2 body has no identifiable target phase.")
    goal["spatial_preferred_deg"] = spatial_preferences(goal, pairs)
    goal["projection_preferred_deg"] = circular_phase(output_vectors)
    goal["projection_concentration"] = np.abs(output_vectors) / matrix.sum(axis=1).to_numpy()
    goal["spatial_minus_projection_deg"] = wrap_degrees(goal.spatial_preferred_deg - goal.projection_preferred_deg)
    goal.to_csv(output / "fc2_preferred_angles.csv")
    angles = np.arange(360)
    summaries, rows, curves = [], [], []
    counts = matrix.sum(axis=0).to_numpy()
    weights = matrix.to_numpy()
    if np.any(counts <= 0) or not np.isfinite(goal[["spatial_preferred_deg", "projection_preferred_deg"]]).all().all():
        raise ValueError("Require finite source phases and FC2 input to every PFL3 cell.")
    for scheme in ("spatial", "projection"):
        preferred = goal[f"{scheme}_preferred_deg"].to_numpy()
        rates = .5 * (1 + np.cos(np.deg2rad(angles[:, None] - preferred)))
        activity = rates @ weights
        vectors = np.exp(1j * np.deg2rad(preferred)) @ weights
        peak = circular_phase(vectors)
        error = wrap_degrees(peak - targets.to_numpy())
        normalized_amplitude = np.abs(vectors) / counts
        pair_difference = wrap_degrees(peak[:12] - peak[12:])
        largest_gaps = []
        for side_peaks in (peak[:12], peak[12:]):
            ordered = np.sort(side_peaks % 360)
            largest_gaps.append(np.diff(np.r_[ordered, ordered[0] + 360]).max())
        summaries.append(dict(scheme=scheme, median_abs_target_error_deg=np.median(abs(error)),
                              max_abs_target_error_deg=max(abs(error)),
                              median_abs_pair_difference_deg=np.median(abs(pair_difference)),
                              max_abs_pair_difference_deg=max(abs(pair_difference)),
                              median_normalized_modulation=np.median(normalized_amplitude),
                              left_largest_gap_deg=largest_gaps[0], right_largest_gap_deg=largest_gaps[1],
                              largest_gap_deg=max(largest_gaps)))
        for i, body in enumerate(targets.index):
            rows.append(dict(scheme=scheme, bodyId=body, side="L" if i < 12 else "R",
                             published_column=i % 12 + 1, target_preferred_deg=targets.iloc[i],
                             estimated_preferred_deg=peak[i], error_deg=error[i],
                             contacts=counts[i], modulation_contact_units=abs(vectors[i]) / 2,
                             normalized_modulation=normalized_amplitude[i]))
        for i, angle in enumerate(angles):
            curves.extend(dict(scheme=scheme, goal_bearing_deg=angle, bodyId=body,
                               contact_weighted_input=activity[i, j], input_fraction=activity[i, j] / counts[j])
                          for j, body in enumerate(targets.index))
        # FC2 activities are explicit, bounded prescribed rates for every input angle.
        pd.DataFrame(rates, index=angles, columns=goal.index).to_csv(output / f"{scheme}_fc2_rates.csv", index_label="goal_bearing_deg")
    results = pd.DataFrame(rows)
    results.to_csv(output / "pfl3_goal_input_preferences.csv", index=False)
    pd.DataFrame(curves).to_csv(output / "pfl3_goal_input_sweep.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "scheme_summary.csv", index=False)
    plot(output, goal, results, pairs, pd.DataFrame(curves))


def plot(output, goal, results, pairs, curves):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    limit = max(20, float(results.error_deg.abs().max()) + 2)
    for ax, scheme in zip(axes[0], ("spatial", "projection"), strict=True):
        for kind, group in goal.groupby("type"):
            ax.scatter(group.fb_output_x_um, group[f"{scheme}_preferred_deg"], s=18, label=kind)
        ax.set(title=f"{scheme.capitalize()} FC2 prescription", xlabel="Median FC2 FB output x (µm)",
               ylabel="Preferred goal bearing (°)", ylim=(-185, 185))
        ax.legend(frameon=False)
        ax.grid(alpha=.18)
    for ax, scheme in zip(axes[1], ("spatial", "projection"), strict=True):
        selected = results.loc[results.scheme.eq(scheme)]
        for side, marker in (("L", "o"), ("R", "x")):
            data = selected.loc[selected.side.eq(side)]
            ax.scatter(data.published_column, data.error_deg, marker=marker, label=f"LAL {side}")
        ax.axhline(0, color="black", lw=.8)
        ax.set(xlabel="Published functional column", ylabel="Peak goal-input error (°)",
               title="PFL3 goal-input preference vs assigned angle", xticks=range(1, 13), ylim=(-limit, limit))
        ax.legend(frameon=False)
        ax.grid(alpha=.18)
    fig.savefig(output / "fc2_goal_input_benchmark.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    for i, scheme in enumerate(("spatial", "projection")):
        for j, side in enumerate(("left", "right")):
            ids = pairs[f"{side}_body"].tolist()
            selected = curves.loc[curves.scheme.eq(scheme)]
            table = selected.pivot(index="bodyId", columns="goal_bearing_deg", values="input_fraction").loc[ids]
            ax = axes[i, j]
            im = ax.imshow(table, aspect="auto", extent=(-.5, 359.5, 12.5, .5), vmin=0, vmax=1,
                           cmap="viridis", interpolation="nearest")
            ax.scatter(pairs.goal_preferred_deg % 360, np.arange(1, 13), color="white", marker="x", s=18)
            ax.set(title=f"{scheme.capitalize()} · {side} LAL", ylabel="Functional column", yticks=range(1, 13))
    for ax in axes[-1]:
        ax.set_xlabel("Supplied goal bearing (°)")
    fig.suptitle("Contact-weighted PFL3 input · white crosses mark assigned goal preferences")
    fig.colorbar(im, ax=axes, label="Fraction of available FC2 contact drive")
    fig.savefig(output / "pfl3_goal_input_sweep.png", dpi=160)
    plt.close(fig)


def run(survey, column_audit, pb_audit, output):
    survey, column_audit, pb_audit = (Path(p).resolve() for p in (survey, column_audit, pb_audit))
    inputs = {str(p): digest(p / "manifest.json") for p in (survey, column_audit, pb_audit)}
    sm, cm, pm = [verify_bundle(p) for p in (survey, column_audit, pb_audit)]
    if (sm["kind"] != "home_vector_pfl3_anatomy_v1" or cm["kind"] != "home_vector_fc2_column_audit_v1"
            or pm["kind"] != "home_vector_pb_heading_audit_v1"
            or not sm["snapshot"] == cm["snapshot"] == pm["snapshot"]
            or any(m["settings"]["survey_manifest_sha256"] != inputs[str(survey)] for m in (cm, pm))):
        raise ValueError("Require matching verified anatomical and PB surveys.")
    output, record = begin(output, "home_vector_fc2_goal_input_v1", inputs=inputs,
                           scheme_names=("spatial", "projection"), heading_alignment="minimum heading RMSE with shared rotation")
    record["analysis_sha256"] = {Path(file).name: digest(file) for file in (__file__, pfl3_steering.__file__)}
    try:
        calculate(survey, column_audit, pb_audit, output)
        for name, sha in inputs.items():
            verify_bundle(name)
            if digest(Path(name) / "manifest.json") != sha:
                raise ValueError("Input survey changed during analysis.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("--column-audit", type=Path, required=True)
    parser.add_argument("--pb-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.survey, args.column_audit, args.pb_audit, args.output)


if __name__ == "__main__":
    main()
