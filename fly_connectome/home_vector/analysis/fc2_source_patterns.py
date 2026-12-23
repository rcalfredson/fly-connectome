"""Resolve direct FC2 drive and its filtered response by source and target type."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import fc2_feedforward_replay as replay
from . import fc2_pool_attribution as attribution
from ..__main__ import begin, fail, finish
from ..data import digest, verify_bundle

plt = replay.plt


def references(data):
    controls = data["controls"]
    travel = replay.wrap_degrees(controls[..., 0] + replay.angle(controls[..., 1:]))
    moving = np.linalg.norm(controls[..., 1:], axis=-1) > 1e-12
    travel[~moving] = np.nan
    decoded = replay.angle(data["decoded"])
    decoded[np.linalg.norm(data["decoded"], axis=-1) < 1e-6] = np.nan
    return dict(home=replay.angle(data["targets"]), decoded=decoded, travel=travel,
                reverse=replay.wrap_degrees(travel + 180))


def windows(suite, data, labels, refs):
    valid = np.linalg.norm(data["targets"], axis=-1) >= 1.
    yield "all", valid
    if suite == "rotated_paths":
        turns = np.array([float(label["history"]) for label in labels])[:, None]
        curved = valid & (turns != 0) & (data["time_s"] > replay.paths.OUTBOUND_S) & np.isfinite(refs["travel"])
        yield "curved", curved
        yield "positive_turn", curved & (turns > 0)
        yield "negative_turn", curved & (turns < 0)
        # Exclude both parallel and antiparallel home/travel directions.
        separation = np.abs(replay.wrap_degrees(refs["home"] - refs["travel"]))
        yield "crosswise", curved & (separation >= 60) & (separation <= 120)
    else:
        yield "shared", valid & (data["time_s"] >= replay.SHARED_START_S)


def measure(pattern, cells, refs, masks):
    vector, _ = replay.harmonic(pattern, cells.spatial_preferred_deg.to_numpy(), cells.type.to_numpy())
    amplitude = np.linalg.norm(vector, axis=-1)
    phase = replay.angle(vector)
    for window, mask in masks.items():
        active = mask & (amplitude >= 1e-8)
        row = dict(window=window, samples=int(mask.sum()), directional_samples=int(active.sum()),
                   median_amplitude=np.median(amplitude[mask]), median_rate=np.median(pattern.mean(axis=-1)[mask]))
        for name, reference in refs.items():
            selected = active & np.isfinite(reference)
            error = replay.wrap_degrees(phase[selected] - reference[selected])
            row[name + "_error_deg"] = np.median(np.abs(error)) if error.size else np.nan
            row[name + "_samples"] = error.size
        yield row


def plot(summary, output):
    subset = summary.query("window == 'crosswise' and signal == 'drive'")
    fig, axes = plt.subplots(1, 4, figsize=(13, 6), layout="constrained")
    keys = ["home", "decoded", "travel", "reverse"]
    for ax, group in zip(axes, ["all", *replay.FC2_TYPES]):
        table = subset[subset.target == group].set_index("source")
        matrix = table[[key + "_error_deg" for key in keys]].to_numpy()
        im = ax.imshow(matrix, vmin=0, vmax=180, cmap="RdBu_r", aspect="auto")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.0f}" if np.isfinite(value) else "–", ha="center", va="center",
                    color="white" if abs(value - 90) > 57 else "black")
        ax.set_xticks(range(4), ["Home", "Decoded", "Travel", "Reverse"], rotation=35, ha="right")
        ax.set_yticks(range(len(table)), table.index if ax is axes[0] else [])
        ax.set_title("All FC2" if group == "all" else group)
    fig.colorbar(im, ax=axes, label="Median absolute angular error (°)")
    fig.suptitle("Direct synaptic drive to FC2 • home and travel directions 60–120° apart")
    fig.savefig(output / "fc2_directional_profiles.png", dpi=160)
    plt.close(fig)


def spatial_plot(output, cells, filtered, weights, sources, time, refs, labels):
    """Show one example at cell resolution, using actual preferred angles."""
    path = 0
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained", sharex=True, sharey=True)
    panels = [("FC2A", "hDeltaJ"), ("FC2C", "hDeltaF"), ("FC2A", "combined"), ("FC2C", "combined")]
    for ax, (target, source) in zip(axes.flat, panels):
        selected = cells.type.eq(target).to_numpy()
        use = sources == source if source != "combined" else np.ones(len(sources), bool)
        pattern = filtered[path][:, use] @ weights[use][:, selected]
        angles = cells.spatial_preferred_deg.to_numpy()[selected]
        # Average neurons with identical assigned preferences.
        levels = np.unique(angles)
        mean = np.stack([pattern[:, angles == level].mean(axis=1) for level in levels])
        x, y = np.meshgrid(time, levels)
        dots = ax.scatter(x, y, c=mean, marker="s", s=11, cmap="viridis", vmin=0, rasterized=True)
        fig.colorbar(dots, ax=ax, shrink=.8)
        for key, color in (("home", "black"), ("travel", "#cb352d"), ("reverse", "#1861cc")):
            line = replay.wrap_degrees(refs[key][path].copy())
            line[1:][np.abs(np.diff(line)) > 180] = np.nan
            line[time == 0] = np.nan
            ax.plot(time, line, color=color, lw=1.6, label=key.capitalize())
        ax.axvline(replay.paths.OUTBOUND_S, color="grey", ls=":")
        ax.set(title=f"{source} → {target}", ylim=(-190, 190), yticks=[-180, -90, 0, 90, 180])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.supylabel("Assigned FC2 preference (°)")
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(f"Filtered input by FC2 preference • {labels[path]['heading_deg']}° start, "
                 f"{labels[path]['history']}°/s turn after 4 s • separate rate scales")
    fig.savefig(output / "fc2_spatial_patterns.png", dpi=160)
    plt.close(fig)


def analyze(training, bundle, settings, output):
    network, circuit, dt, checkpoint = replay.decoded.load_return_network(training, settings["checkpoint"]["update"])
    if checkpoint != settings["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    network.eval()
    cells = pd.read_csv(bundle / "fc2_cells.csv")
    edges = pd.read_csv(bundle / "fc2_feedforward_edges.csv")
    weights = edges.pivot(index="bodyId_pre", columns="bodyId_post", values="effective_weight")
    weights = weights.reindex(index=circuit.dynamic_ids, columns=cells.bodyId).fillna(0).to_numpy()
    sources = np.asarray(circuit.dynamic_types)
    names = np.unique(sources)
    rows = []
    for suite, labels, paths in replay.protocols():
        filtered, raw = attribution.filtered_rates(network, circuit, paths, dt, include_raw=True)
        with np.load(bundle / f"{suite}_rates.npz") as data:
            np.testing.assert_array_equal(data["body_ids"], cells.bodyId)
            bias = replay.BIAS * (1 - np.exp(-data["time_s"] / replay.TAU_S))
            np.testing.assert_allclose(filtered @ weights + bias[None, :, None], data["direct"], rtol=1e-5, atol=1e-5)
            refs = references(data)
            masks = dict(windows(suite, data, labels, refs))
            if suite == "rotated_paths":
                spatial_plot(output, cells, filtered, weights, sources, data["time_s"], refs, labels)
            np.savez_compressed(output / f"{suite}_sources.npz", raw=raw, filtered=filtered,
                                source_type=sources, source_ids=circuit.dynamic_ids, weights=weights,
                                target_ids=cells.bodyId.to_numpy(), time_s=data["time_s"], **refs)
        for signal, rates in (("drive", raw), ("filtered", filtered)):
            for source in [*names, "combined"]:
                selected = sources == source if source != "combined" else np.ones(len(sources), bool)
                pattern = rates[..., selected] @ weights[selected]
                for group in ["all", *replay.FC2_TYPES]:
                    targets = cells.type.eq(group).to_numpy() if group != "all" else np.ones(len(cells), bool)
                    for metrics in measure(pattern[..., targets], cells.loc[targets], refs, masks):
                        rows.append(dict(suite=suite, source=source, target=group, signal=signal, **metrics))
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "directional_profiles.csv", index=False)
    plot(summary, output)


def run(training, bundle, output):
    torch.set_num_threads(1)
    manifest = verify_bundle(bundle)
    settings = manifest["settings"]
    if (manifest["kind"] != "home_vector_hdeltah_feedforward_v1" or settings.get("pool_inputs") != "fc2"
            or settings["inputs"].get(str(training.resolve())) != digest(training / "manifest.json")):
        raise ValueError("Require matching training and FC2-pooled replay bundles")
    output, record = begin(output, "home_vector_fc2_source_patterns_v1", checkpoint=settings["checkpoint"],
                           inputs={str(p.resolve()): digest(p / "manifest.json") for p in (training, bundle)},
                           minimum_distance_mm=1., minimum_amplitude=1e-8, pathway="direct")
    record["analysis_sha256"] = {Path(p).name: digest(p) for p in (__file__, replay.__file__, attribution.__file__)}
    try:
        analyze(training, bundle, settings, output)
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("training", "bundle", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
