"""Replay frozen home-vector activity through anatomical feedforward inputs to FC2."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, encode, sample_protocol, verify_bundle, write_json
from ..model import recurrent_block
from . import pfl3_decoded_return as decoded
from . import vdeltae_readout as paths
from .hdeltag_displacement import paths_at_heading, HISTORIES
from .hdeltag_replay_setup import HEADINGS_DEG, SHARED_START_S
from .pfl3_steering import wrap_degrees


FC2_TYPES = ("FC2A", "FC2B", "FC2C")
CONDITIONS = ("recurrent", "pfns", "combined")
HOME_WEIGHT_MODES = ("learned", "initial-prior", "unit-contacts", "scaled-contacts")
BIAS, TAU_S = .1, .1
SAMPLE_S = .05


def prepare_contacts(circuit, survey, goal_input):
    fc2 = pd.read_csv(goal_input / "fc2_preferred_angles.csv").set_index("bodyId")
    annotated = pd.read_csv(survey / "fc2_columns.csv").set_index("bodyId")
    if (fc2.index.duplicated().any() or set(fc2.index) != set(annotated.index)
            or set(fc2.type) != set(FC2_TYPES)):
        raise ValueError("Require the full anatomically mapped FC2 population.")
    pd.testing.assert_series_equal(fc2.type, annotated.loc[fc2.index, "type"])
    sources = circuit.input_ids + circuit.dynamic_ids
    if set(sources) & set(fc2.index):
        raise ValueError("FC2 must be outside the frozen circuit.")
    source_types = dict(zip(sources, circuit.input_types + circuit.dynamic_types, strict=True))
    incoming = pd.read_csv(survey / "incoming.csv")
    edges = incoming.loc[incoming.bodyId_pre.isin(sources) & incoming.bodyId_post.isin(fc2.index),
                         ["bodyId_pre", "bodyId_post", "weight", "type", "consensusNt"]].copy()
    edges = edges.rename(columns={"weight": "contacts", "type": "source_type"})
    edges["target_type"] = edges.bodyId_post.map(fc2.type)
    if (edges.duplicated(["bodyId_pre", "bodyId_post"]).any()
            or not edges.source_type.eq(edges.bodyId_pre.map(source_types)).all()
            or not edges.consensusNt.eq("acetylcholine").all()
            or not edges.contacts.gt(0).all()):
        raise ValueError("Require verified positive acetylcholine-annotated inputs from the frozen circuit.")
    # Match the home-vector model's per-type projection normalization.
    edges["denominator"] = (edges.groupby(["source_type", "target_type"]).contacts.transform("sum")
                            / edges.target_type.map(fc2.type.value_counts()))
    edges["effective_weight"] = edges.contacts / edges.denominator
    edges["source_group"] = np.where(edges.bodyId_pre.isin(circuit.input_ids), "pfns", "recurrent")
    weights = np.zeros((len(sources), len(fc2)))
    source_index = {b: i for i, b in enumerate(sources)}
    target_index = {b: i for i, b in enumerate(fc2.index)}
    weights[edges.bodyId_pre.map(source_index), edges.bodyId_post.map(target_index)] = edges.effective_weight
    return fc2, edges, weights


def relay_contacts(circuit, fc2, audit):
    """Build only the two directed projections in the hDeltaH relay."""
    neurons = pd.read_csv(audit / "neurons.csv")
    relay = neurons.loc[neurons.type.eq("hDeltaH")].set_index("bodyId")
    if len(relay) != 8 or relay.index.has_duplicates or not relay.consensusNt.eq("acetylcholine").all():
        raise ValueError("Require eight distinct cholinergic hDeltaH cells.")
    home = pd.Series(circuit.dynamic_types, index=circuit.dynamic_ids)
    matrices, tables = [], []
    for direction, sources, targets in (("incoming", home, relay.type), ("outgoing", relay.type, fc2.type)):
        data = pd.read_csv(audit / f"{direction}.csv")
        selected = data.bodyId_pre.isin(sources.index) & data.bodyId_post.isin(targets.index)
        edges = data.loc[selected, ["bodyId_pre", "bodyId_post", "weight"]].rename(columns={"weight": "contacts"})
        edges["source_type"] = edges.bodyId_pre.map(sources)
        edges["target_type"] = edges.bodyId_post.map(targets)
        edges["source_group"] = "recurrent" if direction == "incoming" else "hDeltaH"
        edges["denominator"] = (edges.groupby(["source_type", "target_type"]).contacts.transform("sum")
                                / edges.target_type.map(targets.value_counts()))
        edges["effective_weight"] = edges.contacts / edges.denominator
        matrix = edges.pivot(index="bodyId_pre", columns="bodyId_post", values="effective_weight")
        matrices.append(matrix.reindex(index=sources.index, columns=targets.index).fillna(0).to_numpy())
        tables.append(edges)
    return relay, pd.concat(tables, ignore_index=True), matrices


def pool_inputs(edges, mode):
    """Share a per-contact weight within each selected receiving population.

    Preserve the original sum of weights per target type across all pathways.
    Apply before isolating pathways so their gains stay fixed across conditions.
    """
    if mode not in ("relay", "fc2", "both"):
        raise ValueError(f"Unknown pooling mode: {mode}")
    edges = edges.copy()
    relay = edges.target_type.eq("hDeltaH")
    selected = {"relay": relay, "fc2": ~relay, "both": relay | ~relay}[mode]
    groups = edges.loc[selected].groupby("target_type")
    denominator = groups.contacts.transform("sum") / groups.effective_weight.transform("sum")
    edges.loc[selected, "denominator"] = denominator
    edges.loc[selected, "effective_weight"] = edges.loc[selected, "contacts"] / denominator
    return edges


def protocols():
    _, headings, rotated = paths.replay_protocols(paths.DESIGNS["test"])
    labels = [dict(heading_deg=heading, history=str(turn)) for turn in paths.DESIGNS["test"]["turn_rates"]
              for heading in headings]
    yield "rotated_paths", labels, rotated
    labels, matched = [], []
    for heading in HEADINGS_DEG:
        probes = paths_at_heading(heading)
        for history in HISTORIES:
            labels.append(dict(heading_deg=heading, history=history))
            matched.append(probes[history])
    yield "matched_histories", labels, matched


def coefficient_audit(network, circuit, settings, dt, output):
    learned = network.a.detach().numpy().copy()
    prior = network.a_initial.numpy().copy()
    edges = pd.DataFrame(circuit.edges)
    edges["group"] = np.where(edges.pre.lt(network.input_size), "pfns", "recurrent")
    edges["learned_coefficient"] = learned
    edges["initial_prior_coefficient"] = prior
    # Reconstruct the actual start of the last fine-tuning using the same
    # initializer as training. The stored prior alone is a different reference.
    references = {"initial_prior": prior}
    if "initialization_source" in settings:
        from ..model import HomeVectorNetwork
        from ..pfn_hdeltag import initialize_from_selected

        parent = Path(settings["initialization_source"])
        prepared = Path(settings["source"])
        if (digest(parent / "manifest.json") != settings["initialization_manifest_sha256"]
                or digest(prepared / "manifest.json") != settings["source_manifest_sha256"]):
            raise ValueError("The warm-start sources have changed since training.")
        warm = HomeVectorNetwork(circuit, seed=settings["seed"], recurrence=settings["recurrence"])
        selection = initialize_from_selected(warm, circuit, prepared, parent, dt,
                                              settings["initialization_checkpoint"]["update"])
        if selection["initialization_checkpoint"] != settings["initialization_checkpoint"]:
            raise ValueError("Warm-start reconstruction used a different checkpoint.")
        torch.testing.assert_close(warm.a_initial, network.a_initial, rtol=0, atol=0)
        before = warm.a.detach().numpy().copy()
        references["actual_warm_start"] = before
        edges["warm_start_coefficient"] = before
    edges.to_csv(output / "home_edge_coefficients.csv", index=False)
    rows = []
    for label, values in references.items():
        for group, members in edges.groupby("group"):
            index = members.index.to_numpy()
            a, b = learned[index], values[index]
            w = (members.contacts / members.denominator).to_numpy()
            rows.append(dict(reference=label, group=group, edges=len(index),
                             coefficient_rmse=np.sqrt(np.mean((a-b)**2)),
                             median_abs_change=np.median(abs(a-b)),
                             effective_weight_rmse=np.sqrt(np.mean(((a-b)*w)**2)),
                             sign_difference_fraction=np.mean(np.sign(a)!=np.sign(b)),
                             median_abs_learned=np.median(abs(a)), median_abs_reference=np.median(abs(b))))
    pd.DataFrame(rows).to_csv(output / "home_weight_change_summary.csv", index=False)


def set_home_weights(network, circuit, mode):
    with torch.no_grad():
        if mode == "initial-prior":
            network.a.copy_(network.a_initial)
        elif mode == "unit-contacts":
            network.a.fill_(1.)
        elif mode == "scaled-contacts":
            network.a.fill_(1.)
            network.a[network.pre >= len(circuit.input_ids)] = .1
        elif mode != "learned":
            raise ValueError(f"Unknown home-weight mode: {mode}")


@torch.inference_mode()
def stability_probe(network, circuit, dt, mode):
    # One second of straight walking at the same six test orientations.
    headings = list(range(paths.DESIGNS["test"]["rotation"], 360, 60))
    controls = np.asarray([[h, 1., 0.] for h in headings])
    pfn = network.D.new_tensor(encode(circuit, controls))
    _, rates = network(pfn[:, None].expand(-1, round(1. / dt) + 1, -1), dt)
    recurrent = network.weights()[network.input_size:].numpy()
    eigenvalues = np.linalg.eigvals(recurrent)
    rows = []
    for t in np.arange(0., 1.001, .05):
        activity = rates[:, round(t / dt)].numpy()
        finite = np.isfinite(activity)
        rows.append(dict(mode=mode, time_s=t, finite_fraction=finite.mean(),
                         max_rate=float(np.max(activity[finite])) if finite.any() else None,
                         mean_rate=float(np.mean(activity[finite], dtype=np.float64)) if finite.any() else None,
                         recurrent_spectral_radius=float(np.abs(eigenvalues).max())))
    return rows


def harmonic(rates, preferred, types):
    """Extract the fixed cosine/sine component with a separate DC level per type."""
    radians = np.deg2rad(preferred)
    groups = np.unique(types)
    intercepts = np.stack([types == group for group in groups], axis=1).astype(float)
    design = np.column_stack([intercepts, np.cos(radians), np.sin(radians)])
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("FC2 angular design is rank-deficient.")
    coefficients = rates @ np.linalg.pinv(design).T
    vector = coefficients[..., -2:]
    amplitude = np.linalg.norm(vector, axis=-1)
    baseline = rates.mean(axis=-1)
    return vector, np.divide(amplitude, baseline, out=np.zeros_like(amplitude), where=baseline > 1e-12)


def angle(vector):
    return np.rad2deg(np.arctan2(vector[..., 1], vector[..., 0]))


@torch.inference_mode()
def replay(network, circuit, dt, paths_list, weights, relay=None):
    samples = [sample_protocol(protocol, dt) for protocol in paths_list]
    pfn = network.D.new_tensor(np.stack([encode(circuit, controls) for controls, _ in samples]))
    prediction, rates = network(pfn, dt)
    if not torch.isfinite(rates).all() or not torch.isfinite(prediction).all():
        raise ValueError("Nonfinite home-vector activity under the requested coefficient prescription.")
    indices = np.arange(0, pfn.shape[1], round(SAMPLE_S / dt))
    if not np.isclose(round(SAMPLE_S / dt) * dt, SAMPLE_S, rtol=0, atol=1e-10):
        raise ValueError("Sampling interval does not align with the frozen model timestep.")
    target = np.stack([target[indices] for _, target in samples])
    controls = np.stack([controls[indices] for controls, _ in samples])
    # The same ReLU/exponential-Euler update used by HomeVectorNetwork, with
    # zero FC2 recurrence. Parent states are computed once and never modified.
    def response(drive):
        size = drive.shape[-1]
        initial = drive.new_zeros((drive.shape[0], size))
        zero = drive.new_zeros((size, size))
        bias = drive.new_full((size,), BIAS)
        alpha = drive.new_full((size,), -np.expm1(-dt / TAU_S))
        _, states = recurrent_block(initial, drive[:, :-1].transpose(0, 1), zero, bias, alpha)
        return torch.cat([initial[:, None], states], dim=1)

    w = rates.new_tensor(weights)
    direct = rates @ w[network.input_size:]
    if relay is None:
        secondary = pfn @ w[:network.input_size]
        drives = {"recurrent": direct, "pfns": secondary}
    else:
        incoming, outgoing = relay
        relay_rates = response(rates @ rates.new_tensor(incoming))
        secondary = relay_rates @ rates.new_tensor(outgoing)
        drives = {"direct": direct, "hDeltaH": secondary}
    drives["combined"] = direct + secondary
    result = {name: response(drive)[:, indices].numpy() for name, drive in drives.items()}
    return indices * dt, controls, target, prediction[:, indices].numpy(), result


def evaluate(suite, labels, time, controls, target, decoded_vectors, activities, fc2):
    preferred = fc2.spatial_preferred_deg.to_numpy()
    types = fc2.type.to_numpy()
    truth = angle(target)
    distance = np.linalg.norm(target, axis=-1)
    valid = distance >= 1.
    moving = np.linalg.norm(controls[..., 1:], axis=-1) > 1e-12
    travel = wrap_degrees(controls[..., 0] + np.rad2deg(np.arctan2(controls[..., 2], controls[..., 1])))
    reference = .5 * (1 + np.cos(np.deg2rad(truth[..., None] - preferred)))
    reference[distance < 1e-6] = 0.
    # Verify that the anatomical harmonic estimator recovers the prescribed
    # goal itself even with unequal column and cell-type sampling.
    signal, _ = harmonic(reference, preferred, types)
    np.testing.assert_allclose(wrap_degrees(angle(signal[valid]) - truth[valid]), 0, atol=1e-9)
    rows = []
    decoded_bearing = angle(decoded_vectors)
    decoded_error = np.abs(wrap_degrees(decoded_bearing - truth))
    decoded_error[np.linalg.norm(decoded_vectors, axis=-1) < 1e-6] = 180.
    for name, rates in activities.items():
        for group in ("all", *FC2_TYPES):
            selected = np.ones(len(fc2), dtype=bool) if group == "all" else types == group
            vector, modulation = harmonic(rates[..., selected], preferred[selected], types[selected])
            phase = angle(vector)
            amplitude = np.linalg.norm(vector, axis=-1)
            error = np.abs(wrap_degrees(phase - truth))
            error[amplitude < 1e-8] = 180.
            travel_error = np.abs(wrap_degrees(phase - travel))
            travel_error[amplitude < 1e-8] = 180.
            for i, label in enumerate(labels):
                for j, t in enumerate(time):
                    rows.append(dict(suite=suite, condition=name, population=group, path=i, **label,
                                     time_s=t, true_goal_bearing_deg=truth[i,j], true_distance_mm=distance[i,j],
                                     fc2_bearing_deg=phase[i,j] if amplitude[i,j] >= 1e-8 else None,
                                     bearing_error_deg=error[i,j] if valid[i,j] else None,
                                     travel_bearing_deg=travel[i,j] if moving[i,j] else None,
                                     travel_error_deg=travel_error[i,j] if valid[i,j] and moving[i,j] else None,
                                     amplitude=amplitude[i,j], relative_modulation=modulation[i,j],
                                     mean_rate=rates[i,j,selected].mean(),
                                     decoded_bearing_deg=decoded_bearing[i,j],
                                     decoded_error_deg=decoded_error[i,j] if valid[i,j] else None))
    return pd.DataFrame(rows), reference


def summarize(traces):
    rows = []
    for keys, data in traces.groupby(["suite", "condition", "population"], sort=False):
        valid = data.loc[data.true_distance_mm.ge(1.)]
        rows.append(dict(zip(("suite", "condition", "population"), keys), samples=len(valid),
                         median_abs_bearing_error_deg=valid.bearing_error_deg.median(),
                         median_abs_travel_error_deg=valid.travel_error_deg.median(),
                         fraction_within_15deg=valid.bearing_error_deg.le(15).mean(),
                         median_relative_modulation=valid.relative_modulation.median(),
                         median_mean_rate=valid.mean_rate.median(),
                         decoder_median_abs_bearing_error_deg=valid.decoded_error_deg.median()))
    return pd.DataFrame(rows)


def matched_history_separation(traces):
    selected = traces.loc[traces.suite.eq("matched_histories") & traces.population.eq("all") &
                          traces.time_s.ge(SHARED_START_S)]
    keys = ["condition", "heading_deg", "time_s"]
    forward = selected.loc[selected.history.eq("forward_4mm")].set_index(keys)
    right = selected.loc[selected.history.eq("right_4mm")].set_index(keys).loc[forward.index]
    result = forward.reset_index()[keys].copy()
    for name, column in (("true", "true_goal_bearing_deg"), ("fc2", "fc2_bearing_deg"), ("decoder", "decoded_bearing_deg")):
        result[f"{name}_separation_deg"] = np.abs(wrap_degrees(right[column].to_numpy() - forward[column].to_numpy()))
    return result


def plot(output, traces, separation):
    conditions = traces.condition.unique()
    base = traces.loc[traces.suite.eq("rotated_paths") & traces.population.eq("all")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for ax, turn in zip(axes, paths.DESIGNS["test"]["turn_rates"], strict=True):
        selected = base.loc[base.history.eq(str(turn)) & base.true_distance_mm.ge(1.)]
        for name in conditions:
            values = selected.loc[selected.condition.eq(name)].groupby("time_s").bearing_error_deg.median()
            ax.plot(values.index, values, label=name)
        values = selected.loc[selected.condition.eq("combined")].groupby("time_s").decoded_error_deg.median()
        ax.plot(values.index, values, color="black", ls="--", label="Home-vector decoder")
        ax.axvline(paths.OUTBOUND_S, color="gray", ls=":", lw=.8)
        ax.set(title=f"Turn {turn:+g}°/s", xlabel="Time (s)", ylabel="Median absolute bearing error (°)", ylim=(0, 180))
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(output / "fc2_feedforward_bearing_errors.png", dpi=170)
    plt.close(fig)
    # Compare between different histories while the current inputs match.
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for name in conditions:
        values = separation.loc[separation.condition.eq(name)].groupby("time_s").fc2_separation_deg.median()
        ax.plot(values.index-SHARED_START_S, values, label=name)
    values = separation.loc[separation.condition.eq("combined")].groupby("time_s")[["true_separation_deg", "decoder_separation_deg"]].median()
    ax.plot(values.index-SHARED_START_S, values.true_separation_deg, color="black", label="True goal bearing")
    ax.plot(values.index-SHARED_START_S, values.decoder_separation_deg, color="gray", ls="--", label="Home-vector decoder")
    ax.set(title="Forward vs rightward histories, then identical movement",
           xlabel="Time since common movement (s)", ylabel="Median absolute bearing separation (°)", ylim=(0,180))
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
    fig.savefig(output / "fc2_matched_history_separation.png", dpi=170)
    plt.close(fig)


def run(training, survey, goal_input, output, checkpoint_update=None, home_weights="learned", stability_only=False, hdeltah_audit=None,
        pool="none"):
    if pool != "none" and hdeltah_audit is None:
        raise ValueError("--pool-inputs requires --hdeltah-audit.")
    training, survey, goal_input = (Path(p).resolve() for p in (training, survey, goal_input))
    hashes = {str(p): digest(p / "manifest.json") for p in (training, survey, goal_input)}
    tm, sm, gm = [verify_bundle(p) for p in (training, survey, goal_input)]
    if (tm["kind"] != "home_vector_training_v1" or sm["kind"] != "home_vector_pfl3_anatomy_v1"
            or gm["kind"] != "home_vector_fc2_goal_input_v1"
            or tm["settings"]["source_manifest_sha256"] != sm["settings"]["source_manifest_sha256"]
            or gm["settings"]["inputs"].get(str(survey)) != hashes[str(survey)]):
        raise ValueError("Require matching verified home-vector, anatomical, and FC2 prescription bundles.")
    torch.set_num_threads(1)
    network, circuit, dt, checkpoint = decoded.load_return_network(training, checkpoint_update)
    network.eval()
    fc2, edges, weights = prepare_contacts(circuit, survey, goal_input)
    relay = None
    conditions = CONDITIONS
    kind = "home_vector_fc2_feedforward_replay_v1"
    if hdeltah_audit is not None:
        if stability_only or home_weights != "learned":
            raise ValueError("The hDeltaH comparison requires full replay with learned home weights.")
        audit = Path(hdeltah_audit).resolve()
        hashes[str(audit)] = digest(audit / "manifest.json")
        manifest = verify_bundle(audit)
        inputs = manifest["settings"]["inputs"]
        if (manifest["kind"] != "home_vector_fc2_hdelta_audit_v1"
                or manifest["snapshot"] != sm["snapshot"]
                or any(inputs.get(str(p)) != hashes[str(p)] for p in (survey, goal_input))
                or inputs.get(sm["settings"]["source"]) != tm["settings"]["source_manifest_sha256"]):
            raise ValueError("Require a matching hDeltaH audit.")
        relay_cells, relay_edges, relay = relay_contacts(circuit, fc2, audit)
        edges = pd.concat([edges.loc[edges.source_group.eq("recurrent")], relay_edges], ignore_index=True)
        if pool != "none":
            edges = pool_inputs(edges, pool)

            def matrix(sources, targets):
                table = edges.pivot(index="bodyId_pre", columns="bodyId_post", values="effective_weight")
                return table.reindex(index=sources, columns=targets).fillna(0).to_numpy()

            weights[network.input_size:] = matrix(circuit.dynamic_ids, fc2.index)
            relay = (matrix(circuit.dynamic_ids, relay_cells.index), matrix(relay_cells.index, fc2.index))
        conditions = ("direct", "hDeltaH", "combined")
        kind = "home_vector_hdeltah_feedforward_v1"
    output, record = begin(output, kind, inputs=hashes, checkpoint=checkpoint,
                           fc2_bias=BIAS, fc2_tau_s=TAU_S, neural_dt_s=dt, sample_s=SAMPLE_S,
                           normalization=("per source-type / target-type projection mean contact count" if pool == "none"
                                          else "pool selected target types preserving total weight per target type"),
                           pool_inputs=pool,
                           conditions=conditions, reference="spatial FC2 prescription from true home bearing",
                           phase_measurement="fixed cosine/sine spatial harmonic, separate DC per FC2 type",
                           valid_true_distance_mm=1., fc2_recurrence=False,
                           home_weights=home_weights, home_intrinsic_parameters="frozen learned bias and tau",
                           stability_only=stability_only)
    record["analysis_sha256"] = {Path(file).name: digest(file) for file in (__file__, paths.__file__, decoded.__file__)}
    try:
        if relay is not None:
            relay_cells.to_csv(output / "hdeltah_cells.csv")
            record["settings"].update(hdeltah_bias=BIAS, hdeltah_tau_s=TAU_S, relay_recurrence=False)
        else:
            coefficient_audit(network, circuit, tm["settings"], dt, output)
        probe = stability_probe(network, circuit, dt, "learned")
        set_home_weights(network, circuit, home_weights)
        if home_weights != "learned":
            probe += stability_probe(network, circuit, dt, home_weights)
        pd.DataFrame(probe).to_csv(output / "home_stability_probe.csv", index=False)
        edges.to_csv(output / "fc2_feedforward_edges.csv", index=False)
        fc2.to_csv(output / "fc2_cells.csv")
        projection = edges.groupby(["source_type", "target_type", "source_group"], as_index=False).agg(
            contacts=("contacts", "sum"), pairs=("contacts", "size"), denominator=("denominator", "first"))
        projection.to_csv(output / "projection_counts.csv", index=False)
        tables = []
        frozen = {name: tensor.clone() for name, tensor in network.state_dict().items()}
        for suite, labels, movement in (() if stability_only else protocols()):
            time, controls, target, predictions, activities = replay(network, circuit, dt, movement, weights, relay)
            if suite == "matched_histories":
                shared = controls.reshape(len(HEADINGS_DEG), len(HISTORIES), len(time), 3)[:, :, time >= SHARED_START_S]
                np.testing.assert_array_equal(shared, np.broadcast_to(shared[:, :1], shared.shape))
            traces, reference = evaluate(suite, labels, time, controls, target, predictions, activities, fc2)
            tables.append(traces)
            np.savez_compressed(output / f"{suite}_rates.npz", time_s=time, body_ids=fc2.index.to_numpy(),
                                controls=controls, targets=target, decoded=predictions, spatial_reference=reference, **activities)
            write_json(output / f"{suite}_protocols.json", [dict(**label, protocol=protocol) for label, protocol in zip(labels, movement, strict=True)])
        if not stability_only:
            traces = pd.concat(tables, ignore_index=True)
            traces.to_csv(output / "fc2_phase_traces.csv", index=False)
            summarize(traces).to_csv(output / "fc2_phase_summary.csv", index=False)
            separation = matched_history_separation(traces)
            separation.to_csv(output / "matched_history_separation.csv", index=False)
            plot(output, traces, separation)
        for name, tensor in network.state_dict().items():
            torch.testing.assert_close(tensor, frozen[name], rtol=0, atol=0)
        for name, sha in hashes.items():
            verify_bundle(name)
            if digest(Path(name) / "manifest.json") != sha:
                raise ValueError("A replay input changed during evaluation.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--goal-input", type=Path, required=True)
    parser.add_argument("--checkpoint-update", type=int)
    parser.add_argument("--hdeltah-audit", type=Path, help="Compare direct, hDeltaH-only and combined FC2 pathways.")
    parser.add_argument("--pool-inputs", choices=("none", "relay", "fc2", "both"), default="none",
                        help="Pool source types onto hDeltaH, FC2 subtypes, or both in the relay assay.")
    parser.add_argument("--home-weights", choices=HOME_WEIGHT_MODES, default="learned")
    parser.add_argument("--stability-only", action="store_true", help="Run the one-second activity probe without the full FC2 replays.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.training, args.survey, args.goal_input, args.output, args.checkpoint_update, args.home_weights, args.stability_only, args.hdeltah_audit, args.pool_inputs)


if __name__ == "__main__":
    main()
