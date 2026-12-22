"""Fit positive anatomical inputs to FC2 while freezing the home-vector circuit."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, nnls
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, encode, sample_protocol, verify_bundle, write_json
from ..model import recurrent_block
from . import fc2_feedforward_replay as replay

CONDITIONS = ("unit", "common_gain", "bounded", "nonnegative")
BOUNDS = (.5, 2.)


def suites():
    for name in ("fit", "validation", "test"):
        design = replay.paths.DESIGNS[name]
        _, headings, protocols = replay.paths.replay_protocols(design)
        labels = [dict(heading_deg=h, history=str(turn))
                  for turn in design["turn_rates"] for h in headings]
        yield name, labels, protocols
    yield next(item for item in replay.protocols() if item[0] == "matched_histories")


@torch.inference_mode()
def collect(network, circuit, dt, protocols, fc2):
    samples = [sample_protocol(p, dt) for p in protocols]
    pfn = network.D.new_tensor(np.stack([encode(circuit, c) for c, _ in samples]))
    predicted, rates = network(pfn, dt)
    if not torch.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("Require finite nonnegative frozen home-vector rates.")
    step = round(replay.SAMPLE_S / dt)
    if not np.isclose(step * dt, replay.SAMPLE_S):
        raise ValueError("Sampling interval must align with the neural timestep.")
    indices = np.arange(0, rates.shape[1], step)
    alpha = -np.expm1(-dt / replay.TAU_S)
    # With positive weights and bias, ReLU is the identity. Filtering each
    # presynaptic rate before multiplying by weights gives the same dynamics.
    filtered = lfilter([0., alpha], [1., alpha - 1.], rates.numpy(), axis=1)[:, indices].copy()
    bias = replay.BIAS * (1 - (1 - alpha) ** indices)
    controls = np.stack([c[indices] for c, _ in samples])
    target = np.stack([t[indices] for _, t in samples])
    truth = replay.angle(target)
    reference = .5 * (1 + np.cos(np.deg2rad(truth[..., None] - fc2.spatial_preferred_deg.to_numpy())))
    reference[np.linalg.norm(target, axis=-1) < 1e-6] = 0.
    return indices * dt, controls, target, predicted[:, indices].numpy(), filtered, bias, reference, rates[:1].clone()


def fit_weights(filtered, bias, target, reference, anatomical):
    valid = np.linalg.norm(target, axis=-1) >= 1.
    x = filtered[valid]
    y = (reference - bias[None, :, None])[valid]
    drive = x @ anatomical
    gain = max(0., np.sum(drive * y) / np.sum(drive ** 2))
    if not np.isfinite(gain) or gain <= 0.:
        raise ValueError("A positive common gain is required for the bounded fit.")
    common = gain * anatomical
    bounded, nonnegative = np.zeros_like(common), np.zeros_like(common)
    for cell in range(common.shape[1]):
        partners = common[:, cell] > 0
        design = x[:, partners] * common[partners, cell]
        q, r = np.linalg.qr(design, mode="reduced")
        response = q.T @ y[:, cell]
        fit = lsq_linear(r, response, bounds=BOUNDS)
        if not fit.success:
            raise RuntimeError(f"Bounded fit failed for FC2 index {cell}: {fit.message}")
        bounded[partners, cell] = common[partners, cell] * fit.x
        nonnegative[partners, cell] = common[partners, cell] * nnls(r, response, maxiter=100 * len(response))[0]
    return dict(zip(CONDITIONS, (anatomical, common, bounded, nonnegative), strict=True))


@torch.inference_mode()
def check_dynamics(rates, weights, dt, sampled):
    w = rates.new_tensor(weights)
    initial = w.new_zeros((1, w.shape[1]))
    alpha = w.new_full((w.shape[1],), -np.expm1(-dt / replay.TAU_S))
    _, response = recurrent_block(initial, (rates @ w)[:, :-1].transpose(0, 1),
                                  w.new_zeros((w.shape[1], w.shape[1])),
                                  w.new_full((w.shape[1],), replay.BIAS), alpha)
    actual = torch.cat([initial[:, None], response], dim=1)[:, ::round(replay.SAMPLE_S / dt)]
    np.testing.assert_allclose(actual.numpy(), sampled[:1], rtol=2e-5, atol=2e-5)


def run(training, survey, goal_input, output, checkpoint_update=None):
    training, survey, goal_input = (Path(p).resolve() for p in (training, survey, goal_input))
    hashes = {str(p): digest(p / "manifest.json") for p in (training, survey, goal_input)}
    tm, sm, gm = [verify_bundle(p) for p in (training, survey, goal_input)]
    if (tm["kind"] != "home_vector_training_v1" or sm["kind"] != "home_vector_pfl3_anatomy_v1"
            or gm["kind"] != "home_vector_fc2_goal_input_v1"
            or tm["settings"]["source_manifest_sha256"] != sm["settings"]["source_manifest_sha256"]
            or gm["settings"]["inputs"].get(str(survey)) != hashes[str(survey)]):
        raise ValueError("Require matching verified training, anatomy and goal-input bundles.")
    torch.set_num_threads(1)
    network, circuit, dt, checkpoint = replay.decoded.load_return_network(training, checkpoint_update)
    network.eval()
    fc2, edges, anatomical = replay.prepare_contacts(circuit, survey, goal_input)
    anatomical = anatomical[network.input_size:]
    edges = edges.loc[edges.source_group.eq("recurrent")].copy()
    source_index = {b: i for i, b in enumerate(circuit.dynamic_ids)}
    target_index = {b: i for i, b in enumerate(fc2.index)}
    edge_indices = (edges.bodyId_pre.map(source_index), edges.bodyId_post.map(target_index))
    frozen = {name: tensor.clone() for name, tensor in network.state_dict().items()}
    output, record = begin(output, "home_vector_fc2_connection_assay_v1",
                           inputs=hashes, checkpoint=checkpoint, conditions=CONDITIONS,
                           bounded_multiplier=BOUNDS, neural_dt_s=dt, sample_s=replay.SAMPLE_S,
                           fc2_bias=replay.BIAS, fc2_tau_s=replay.TAU_S,
                           fit_design=replay.paths.DESIGNS["fit"], validation_design=replay.paths.DESIGNS["validation"],
                           test_design=replay.paths.DESIGNS["test"], fit_min_distance_mm=1.,
                           objective="FC2 spatial prescription activity squared error",
                           direct_pfn_inputs=False, fc2_recurrence=False)
    record["analysis_sha256"] = {Path(f).name: digest(f) for f in
                                 (__file__, replay.__file__, replay.paths.__file__, replay.decoded.__file__)}
    try:
        tables, errors = [], []
        for suite, labels, protocols in suites():
            time, controls, target, predicted, filtered, bias, reference, rates = collect(
                network, circuit, dt, protocols, fc2)
            if suite == "fit":
                weights = fit_weights(filtered, bias, target, reference, anatomical)
                for name, w in weights.items():
                    if (w < 0).any() or (w[anatomical == 0] != 0).any():
                        raise ValueError("Fit changed the anatomical support or sign.")
                    edges[f"{name}_coefficient"] = w[edge_indices] / anatomical[edge_indices]
                edges.to_csv(output / "fc2_connection_coefficients.csv", index=False)
                fc2.to_csv(output / "fc2_cells.csv")
            activities = {name: filtered @ w + bias[None, :, None] for name, w in weights.items()}
            for name, w in weights.items():
                check_dynamics(rates, w, dt, activities[name])
            if suite == "matched_histories":
                shared = controls.reshape(len(replay.HEADINGS_DEG), len(replay.HISTORIES), len(time), 3)
                shared = shared[:, :, time >= replay.SHARED_START_S]
                np.testing.assert_array_equal(shared, np.broadcast_to(shared[:, :1], shared.shape))
            traces, measured_reference = replay.evaluate(suite, labels, time, controls, target, predicted, activities, fc2)
            np.testing.assert_allclose(reference, measured_reference)
            tables.append(traces)
            valid = np.linalg.norm(target, axis=-1) >= 1.
            for name, activity in activities.items():
                errors.append(dict(suite=suite, condition=name,
                                   activity_rmse=np.sqrt(np.mean((activity[valid] - reference[valid]) ** 2))))
            np.savez_compressed(output / f"{suite}_rates.npz", time_s=time, controls=controls,
                                body_ids=fc2.index.to_numpy(), targets=target, decoded=predicted,
                                spatial_reference=reference, **activities)
            write_json(output / f"{suite}_protocols.json",
                       [dict(**label, protocol=p) for label, p in zip(labels, protocols, strict=True)])
            print(f"Completed {suite}", flush=True)
        traces = pd.concat(tables, ignore_index=True)
        traces.to_csv(output / "fc2_phase_traces.csv", index=False)
        replay.summarize(traces).to_csv(output / "fc2_phase_summary.csv", index=False)
        pd.DataFrame(errors).to_csv(output / "activity_errors.csv", index=False)
        separation = replay.matched_history_separation(traces)
        separation.to_csv(output / "matched_history_separation.csv", index=False)
        for name, tensor in network.state_dict().items():
            torch.testing.assert_close(tensor, frozen[name], rtol=0, atol=0)
        for name, sha in hashes.items():
            verify_bundle(name)
            if digest(Path(name) / "manifest.json") != sha:
                raise ValueError("An assay input changed during evaluation.")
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.training, args.survey, args.goal_input, args.output, args.checkpoint_update)


if __name__ == "__main__":
    main()
