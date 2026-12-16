"""Test direct PFN input to hDeltaG at fixed gains on frozen replays."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..__main__ import begin, fail, finish
from ..data import Circuit, digest, verify_bundle
from ..hdeltac import PAIR, contact_matrix
from ..model import HomeVectorNetwork
from .pfl3_decoded_return import load_return_network
from .reliable_evaluation import csv_rows
from .vdeltae_readout import DESIGNS, END_S, LATE_S, SOUTHWEST, replay, score_rows


PFN_TYPES = ("PFNd", "PFNv")
TARGET = "hDeltaG"


def add_projections(circuit, census):
    inputs = dict(zip(circuit.input_ids, circuit.input_types, strict=True))
    target_ids = [body for body, kind in zip(circuit.dynamic_ids, circuit.dynamic_types, strict=True)
                  if kind == TARGET]
    if not target_ids:
        raise ValueError("The circuit must include hDeltaG.")
    targets = pd.read_csv(census / "targets.csv")
    audited = targets.loc[targets.type.eq(TARGET), "bodyId"]
    if audited.duplicated().any() or set(audited) != set(target_ids):
        raise ValueError("Census hDeltaG IDs differ from the circuit.")
    census_rows = pd.read_csv(census / "incoming_connections.csv")
    rows = census_rows.loc[census_rows.bodyId_post.isin(target_ids)
                          & census_rows.bodyId_pre.isin(inputs)]
    if not rows.type.eq(rows.bodyId_pre.map(inputs)).all():
        raise ValueError("Census PFN types differ from the circuit.")
    pre_index = {body: i for i, body in enumerate(circuit.input_ids)}
    post_index = {body: i for i, body in enumerate(circuit.dynamic_ids)}
    edges = []
    for source in PFN_TYPES:
        selected = rows.loc[rows.type.eq(source), [*PAIR, "weight"]].sort_values(PAIR)
        source_ids = [body for body, kind in inputs.items() if kind == source]
        matrix = contact_matrix(selected, source_ids, target_ids)
        denominator = float(matrix.to_numpy().sum() / len(target_ids))
        if denominator <= 0:
            raise ValueError(f"No direct {source} contacts to hDeltaG in the verified census.")
        edges.extend(dict(pre=pre_index[edge.bodyId_pre], post=post_index[edge.bodyId_post],
                          contacts=int(edge.weight), denominator=denominator,
                          source_type=source, target_type=TARGET)
                     for edge in selected.itertuples(index=False))
    return Circuit(**dict(circuit.as_dict(), edges=[*circuit.edges, *edges])), edges


def expand_checkpoint(network, circuit):
    expanded = HomeVectorNetwork(circuit, recurrence=network.recurrence, dtype=network.D.dtype)
    expanded.eval()
    with torch.no_grad():
        expanded.a[:len(network.a)].copy_(network.a)
        for name in ("bias", "tau", "D", "d"):
            getattr(expanded, name).copy_(getattr(network, name))
    return expanded


def orientation_scores(time, headings, design, target, predictions, activity):
    late = (time >= LATE_S) & (time < END_S)
    rows = []
    for condition, prediction in predictions.items():
        for i, turn in enumerate(design["turn_rates"]):
            for j, heading in enumerate(headings):
                index = i * len(headings) + j
                error = (prediction[index, late] - target[index, late]).mean(axis=0)
                rows.append(dict(condition=condition, turn_deg_s=turn, initial_heading_deg=heading,
                                 late_x_error_mm=error[0], late_y_error_mm=error[1],
                                 late_northeast_error_mm=-error @ SOUTHWEST,
                                 late_mean_hdeltag_rate=activity[condition][index, late].mean()))
    return rows


def plot(output, rows):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True, layout="constrained")
    for ax, (turn, title) in zip(axes, ((0, "Straight"), (102, "Clockwise"), (-102, "Counterclockwise")),
                                 strict=True):
        for condition, label in (("original", "Checkpoint"), ("direct_pfn", "Direct PFN input")):
            group = [row for row in rows if row["turn_deg_s"] == turn and row["condition"] == condition]
            headings = [row["initial_heading_deg"] for row in group]
            ax.plot(headings, [row["late_northeast_error_mm"] for row in group], marker="o", label=label)
        ax.axhline(0, color="0.55", lw=.8)
        ax.set(title=title, xlabel="Initial movement heading (°)", xticks=headings)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean error toward northeast (mm)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(output / "northeast_error_by_heading.png", dpi=175)
    plt.close(fig)


def plot_gain_sweep(output, rows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    measures = (
        ("median_angle_error_deg", "Median bearing error (°)", 1),
        ("late_mean_error_southwest_mm", "Mean error toward northeast (mm)", -1),
        ("late_mean_hdeltag_rate", "Mean late hDeltaG activity", 1),
    )
    for ax, (field, label, sign) in zip(axes, measures, strict=True):
        for turn, name in (("0", "Straight"), ("102", "Clockwise"), ("-102", "Counterclockwise")):
            selected = [row for row in rows if row["turn_deg_s"] == turn]
            ax.plot([row["gain"] for row in selected], [sign * row[field] for row in selected],
                    marker="o", label=name)
        smallest = min(row["gain"] for row in rows if row["gain"] > 0)
        ax.set_xscale("symlog", linthresh=smallest)
        ax.set(xlabel="New PFN edge gain", ylabel=label)
        ax.grid(alpha=.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(output / "gain_sweep.png", dpi=175)
    plt.close(fig)


@torch.inference_mode()
def run(training, census, output, gains=(1.,)):
    if not gains or not np.isfinite(gains).all() or min(gains) < 0 or max(gains) == 0:
        raise ValueError("Supply finite, nonnegative gains with at least one positive value.")
    gains = sorted(set(gains) - {0.})
    torch.set_num_threads(1)
    training_manifest = verify_bundle(training)
    if training_manifest["kind"] != "home_vector_training_v1":
        raise ValueError("Use a completed home-vector training run.")
    prepared = Path(training_manifest["settings"]["source"])
    prepared_manifest = verify_bundle(prepared)
    if digest(prepared / "manifest.json") != training_manifest["settings"]["source_manifest_sha256"]:
        raise ValueError("The prepared manifest differs from the training source.")
    census_manifest = verify_bundle(census)
    if not {"targets.csv", "incoming_connections.csv"} <= census_manifest["artifacts"].keys():
        raise ValueError("Require verified census targets and incoming contacts.")
    provenance = json.loads((prepared / "sources.json").read_text())
    if provenance["snapshot"] != census_manifest["snapshot"]:
        raise ValueError("The census and training source must use the same MaleCNS snapshot.")
    network, circuit, dt, checkpoint = load_return_network(training)
    network.eval()
    if circuit.as_dict() != json.loads((prepared / "circuit.json").read_text()):
        raise ValueError("The selected checkpoint must use the prepared anatomical circuit.")
    expanded_circuit, edges = add_projections(circuit, census)
    expanded = expand_checkpoint(network, expanded_circuit)
    old_count = len(circuit.edges)
    initialized = expanded.a[old_count:].clone()
    torch.testing.assert_close(initialized, torch.ones_like(initialized), rtol=0, atol=0)

    design = DESIGNS["test"]
    output, manifest = begin(
        output, "home_vector_pfn_hdeltag_frozen_replay_v1",
        training=str(training), checkpoint=checkpoint, census=str(census),
        census_manifest_sha256=digest(census / "manifest.json"), source=str(prepared),
        source_manifest_sha256=digest(prepared / "manifest.json"), design=design,
        initialized_coefficient=1., tested_gains=[0., *gains], analysis_sha256=digest(__file__),
    )
    try:
        time, headings, rates, target, prediction = replay(network, circuit, dt, design)
        expanded.a[old_count:].zero_()
        _, _, off_rates, off_target, off_prediction = replay(expanded, expanded_circuit, dt, design)
        np.testing.assert_array_equal(off_target, target)
        np.testing.assert_array_equal(off_rates, rates)
        np.testing.assert_array_equal(off_prediction, prediction)
        projection = [dict(edge, pre_body_id=circuit.input_ids[edge["pre"]],
                           post_body_id=circuit.dynamic_ids[edge["post"]]) for edge in edges]
        csv_rows(output / "added_edges.csv", projection)
        mask = np.asarray(circuit.dynamic_types) == TARGET
        predictions = {"original": prediction}
        activity = {"original": rates[..., mask]}
        conditions = {"original": 0.}
        for gain in gains:
            condition = "direct_pfn" if gain == 1. else f"gain_{gain}"
            expanded.a[old_count:].copy_(initialized * gain)
            _, _, on_rates, on_target, on_prediction = replay(expanded, expanded_circuit, dt, design)
            np.testing.assert_array_equal(on_target, target)
            if not (np.isfinite(on_rates).all() and np.isfinite(on_prediction).all()):
                raise ValueError(f"Gain {gain:g} produced nonfinite activity or estimates.")
            conditions[condition] = gain
            predictions[condition] = on_prediction
            activity[condition] = on_rates[..., mask]

        rows = orientation_scores(time, headings, design, target, predictions, activity)
        for row in rows:
            row["gain"] = conditions[row["condition"]]
        scores = list(score_rows(time, design, headings, target, predictions))
        for row in scores:
            condition, turn = row["readout"], row["turn_deg_s"]
            row["gain"] = conditions[condition]
            row["late_mean_hdeltag_rate"] = np.mean([
                by_heading["late_mean_hdeltag_rate"] for by_heading in rows
                if by_heading["condition"] == condition
                and (turn == "all" or str(by_heading["turn_deg_s"]) == turn)
            ])
        csv_rows(output / "replay_scores.csv", scores)
        csv_rows(output / "orientation_scores.csv", rows)
        np.savez_compressed(output / "replays.npz", time_s=time, headings_deg=headings,
                            turn_rates_deg_s=design["turn_rates"], target_mm=target,
                            **{f"prediction_{key}": values for key, values in predictions.items()},
                            **{f"hdeltag_rates_{key}": values for key, values in activity.items()})
        if gains == [1.]:
            plot(output, rows)
        else:
            plot_gain_sweep(output, scores)
        finish(output, manifest)
    except Exception as error:
        fail(output, manifest, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", required=True, type=Path)
    parser.add_argument("--census", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gains", type=float, nargs="+", default=(1.,),
                        help="Fixed gains on both new projections. Gain zero is included automatically.")
    args = parser.parse_args()
    run(args.training, args.census, args.output, args.gains)


if __name__ == "__main__":
    main()
