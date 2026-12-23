"""Attribute direct FC2 bearing improvements to changes in presynaptic weights."""

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

from . import fc2_feedforward_replay as replay
from ..__main__ import begin, fail, finish
from ..data import digest, encode, sample_protocol, verify_bundle


def contributions(errors, names):
    """Positive values mean lower error. Average over all switch orders exactly."""
    n = len(names)
    full = (1 << n) - 1
    rows = []
    for i, name in enumerate(names):
        bit = 1 << i
        benefit = sum((errors[m] - errors[m | bit]) / (n * comb(n - 1, m.bit_count()))
                      for m in range(full) if not m & bit)
        rows.append(dict(source=name, alone_error=errors[bit], reverted_error=errors[full ^ bit],
                         alone_gain=errors[0] - errors[bit], last_gain=errors[full ^ bit] - errors[full],
                         shapley_gain=benefit))
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.shapley_gain.sum(), errors[0] - errors[full], atol=1e-9)
    return table


@torch.inference_mode()
def filtered_rates(network, circuit, paths, dt, *, include_raw=False):
    # Positive bias, nonnegative rates and weights, no FC2 recurrence. The ReLU
    # is linear here, so we can filter the sources once before applying weights.
    samples = [sample_protocol(path, dt) for path in paths]
    pfn = network.D.new_tensor(np.stack([encode(circuit, x) for x, _ in samples]))
    _, rates = network(pfn, dt)
    if rates.min() < 0 or replay.BIAS < 0:
        raise ValueError("Require nonnegative feedforward drive.")
    alpha = -np.expm1(-dt / replay.TAU_S)
    stride = round(replay.SAMPLE_S / dt)
    state = np.zeros_like(rates[:, 0].numpy(), dtype=float)
    output = []
    for step, drive in enumerate(rates.numpy().swapaxes(0, 1)):
        if step % stride == 0:
            output.append(state.copy())
        state += alpha * (drive - state)
    filtered = np.stack(output, axis=1)
    if include_raw:
        return filtered, rates.numpy()[:, ::stride].copy()
    return filtered


def analyze(training, bundles, output, settings):
    network, circuit, dt, checkpoint = replay.decoded.load_return_network(training, settings["checkpoint"]["update"])
    assert checkpoint == settings["checkpoint"]
    network.eval()
    cells = pd.read_csv(bundles[0] / "fc2_cells.csv")
    types = cells.type.to_numpy()
    preferred = cells.spatial_preferred_deg.to_numpy()
    sources = np.asarray(circuit.dynamic_types)
    names = np.unique(sources)
    weights = []
    for bundle in bundles:
        edges = pd.read_csv(bundle / "fc2_feedforward_edges.csv")
        matrix = edges.pivot(index="bodyId_pre", columns="bodyId_post", values="effective_weight")
        weights.append(matrix.reindex(index=circuit.dynamic_ids, columns=cells.bodyId).fillna(0).to_numpy())
    if np.min(weights) < 0:
        raise ValueError("Expected excitatory connections.")
    tables = []
    for suite, _, paths in replay.protocols():
        rates = filtered_rates(network, circuit, paths, dt)
        for w, bundle in zip(weights, bundles):
            with np.load(bundle / f"{suite}_rates.npz") as data:
                np.testing.assert_array_equal(data["body_ids"], cells.bodyId)
                target = data["targets"]
                time = data["time_s"]
                bias = replay.BIAS * (1 - np.exp(-time / replay.TAU_S))
                np.testing.assert_allclose(rates @ w + bias[None, :, None], data["direct"], rtol=1e-5, atol=1e-5)
        valid = np.linalg.norm(target, axis=-1) >= 1
        truth = replay.angle(target[valid])
        # The common bias contributes only to the fitted intercepts.
        def vector(w):
            return replay.harmonic(rates[valid] @ w, preferred, types)[0]

        base = vector(weights[0])
        changes = np.stack([vector((weights[1] - weights[0]) * (sources == name)[:, None]) for name in names])
        rows = []
        for mask in range(1 << len(names)):
            chosen = [i for i in range(len(names)) if mask & (1 << i)]
            v = base + changes[chosen].sum(axis=0)
            error = np.abs(replay.wrap_degrees(replay.angle(v) - truth))
            error[np.linalg.norm(v, axis=-1) < 1e-8] = 180.
            rows.append(dict(mask=mask, pooled_sources=",".join(names[chosen]), median_error_deg=np.median(error)))
        scores = pd.DataFrame(rows)
        scores.to_csv(output / f"{suite}_combinations.csv", index=False)
        table = contributions(scores.median_error_deg.to_numpy(), names)
        tables.append(table.assign(suite=suite))
    summary = pd.concat(tables)
    summary.to_csv(output / "contributions_deg.csv", index=False)
    order = tables[0].sort_values("shapley_gain").source
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    for ax, table, title in zip(axes, tables, ["Rotated paths", "Matched histories"]):
        values = table.set_index("source").loc[order]
        ax.barh(order, values.shapley_gain, color="#488898", label="Average across switch orders")
        ax.scatter(values.alone_gain, order, color="#cf580b", label="Changed first")
        ax.scatter(values.last_gain, order, marker="x", color="black", label="Changed last")
        ax.axvline(0, color="grey", lw=.8)
        ax.set(title=title, xlabel="Reduction in median bearing error (°)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.suptitle("Direct inputs to FC2 • effect of switching each source to pooled weights")
    fig.savefig(output / "fc2_source_contributions.png", dpi=160)
    plt.close(fig)


def run(training, original, pooled, output):
    torch.set_num_threads(1)
    bundles = [original, pooled]
    a, b = [verify_bundle(p)["settings"] for p in bundles]
    if (a.get("pool_inputs", "none") != "none" or b["pool_inputs"] != "fc2"
            or a["inputs"] != b["inputs"] or a["checkpoint"] != b["checkpoint"]
            or a["inputs"].get(str(training.resolve())) != digest(training / "manifest.json")):
        raise ValueError("Require matching original and FC2-pooled hDeltaH replays.")
    output, record = begin(output, "home_vector_fc2_pool_attribution_v1",
                           inputs={str(p.resolve()): digest(p / "manifest.json") for p in [training, *bundles]},
                           checkpoint=a["checkpoint"], pathway="direct", minimum_distance_mm=1.)
    record["analysis_sha256"] = {Path(p).name: digest(p) for p in (__file__, replay.__file__)}
    try:
        analyze(training, bundles, output, a)
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("training", "original", "pooled", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
