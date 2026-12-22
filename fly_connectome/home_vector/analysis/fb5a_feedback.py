"""Test anatomical FC2-FB5A feedback in stimulation and frozen home-vector replays."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, encode, sample_protocol, verify_bundle, write_json
from ..model import recurrent_block
from . import fc2_feedforward_replay as replay

GAINS = (0., .1, 1., 3., 10.)
INPUT_MODES = ("unit", "common_gain", "bounded")
STIM_START, STIM_END, STIM_DURATION = 2., 3., 5.
STIM_CENTERS = np.arange(0., 360., 30.)
STIM_WIDTH, STIM_AMPLITUDE, TONIC_DRIVE = 30., 1., .5


def feedback_weights(fc2, anatomy):
    fb5a = pd.read_csv(anatomy / "neurons.csv").set_index("bodyId")
    if fb5a.index.duplicated().any() or len(fb5a) != 4 or not fb5a.consensusNt.eq("gaba").all():
        raise ValueError("Require the four GABA-annotated FB5A cells.")
    cells = pd.concat([fc2, fb5a])
    index = {body: i for i, body in enumerate(cells.index)}
    if len(index) != len(cells):
        raise ValueError("Overlapping feedback populations.")
    incoming = pd.read_csv(anatomy / "incoming.csv")
    outgoing = pd.read_csv(anatomy / "outgoing.csv")
    edges = pd.concat([incoming.loc[incoming.bodyId_pre.isin(fc2.index) & incoming.bodyId_post.isin(fb5a.index)],
                       outgoing.loc[outgoing.bodyId_pre.isin(fb5a.index) & outgoing.bodyId_post.isin(fc2.index)]],
                      ignore_index=True)[["bodyId_pre", "bodyId_post", "weight"]].rename(columns={"weight": "contacts"})
    if (edges.duplicated(["bodyId_pre", "bodyId_post"]).any() or not edges.contacts.gt(0).all()
            or len(edges) != 2 * len(fc2) * len(fb5a)):
        raise ValueError("Require the verified complete bidirectional FC2-FB5A wiring.")
    edges["source_type"] = edges.bodyId_pre.map(cells.type)
    edges["target_type"] = edges.bodyId_post.map(cells.type)
    edges["denominator"] = (edges.groupby(["source_type", "target_type"]).contacts.transform("sum")
                            / edges.target_type.map(cells.type.value_counts()))
    edges["unit_weight"] = (edges.contacts / edges.denominator).where(edges.source_type.ne("FB5A"),
                                                                      -edges.contacts / edges.denominator)
    matrix = np.zeros((len(cells), len(cells)))
    matrix[edges.bodyId_pre.map(index), edges.bodyId_post.map(index)] = edges.unit_weight
    return fb5a, edges, matrix


def feedforward_weights(circuit, fc2, edges, anatomical, fitted):
    recurrent = edges.loc[edges.source_group.eq("recurrent")].copy()
    keys = ["bodyId_pre", "bodyId_post"]
    coefficients = pd.read_csv(fitted / "fc2_connection_coefficients.csv").set_index(keys)
    reference = recurrent.set_index(keys)
    pd.testing.assert_frame_equal(reference[["contacts", "effective_weight"]].sort_index(),
                                  coefficients[["contacts", "effective_weight"]].sort_index())
    source_index = {b: i for i, b in enumerate(circuit.dynamic_ids)}
    target_index = {b: i for i, b in enumerate(fc2.index)}
    positions = (recurrent.bodyId_pre.map(source_index), recurrent.bodyId_post.map(target_index))
    result = {}
    for name in INPUT_MODES:
        w = anatomical.copy()
        values = coefficients.loc[reference.index, f"{name}_coefficient"].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Require finite nonnegative feedforward coefficients.")
        w[positions] *= values
        result[name] = w
    return result


@torch.inference_mode()
def simulate(drive, matrix, gain, dt, fc2_size):
    weights = drive.new_tensor(matrix)
    weights[fc2_size:, :fc2_size] *= gain
    padding = drive.new_zeros((*drive.shape[:2], weights.shape[0] - fc2_size))
    external = torch.cat([drive, padding], dim=-1)
    initial = external.new_zeros((drive.shape[0], weights.shape[0]))
    bias = external.new_full((weights.shape[0],), replay.BIAS)
    alpha = external.new_full((weights.shape[0],), -np.expm1(-dt / replay.TAU_S))
    _, states = recurrent_block(initial, external[:, :-1].transpose(0, 1), weights, bias, alpha)
    step = round(replay.SAMPLE_S / dt)
    if not np.isclose(step * dt, replay.SAMPLE_S, rtol=0, atol=1e-10):
        raise ValueError("Sampling interval must align with neural timestep.")
    sampled = torch.cat([initial[:, None], states], dim=1)[:, ::step].numpy()
    if not np.isfinite(sampled).all():
        raise ValueError("Nonfinite feedback activity.")
    return sampled[..., :fc2_size], sampled[..., fc2_size:]


def stimulate(matrix, fc2, dt, output, dtype):
    time = np.arange(round(STIM_DURATION / dt) + 1) * dt
    distance = abs(replay.wrap_degrees(fc2.spatial_preferred_deg.to_numpy()[None, :] - STIM_CENTERS[:, None]))
    selected = distance <= STIM_WIDTH
    drive = np.full((len(STIM_CENTERS), len(time), len(fc2)), TONIC_DRIVE)
    drive += STIM_AMPLITUDE * selected[:, None, :] * ((time >= STIM_START) & (time < STIM_END))[None, :, None]
    drive = torch.as_tensor(drive, dtype=dtype)
    sampled_time = time[::round(replay.SAMPLE_S / dt)]
    rows, activities = [], {}
    for gain in GAINS:
        rates, fb5a = simulate(drive, matrix, gain, dt, len(fc2))
        before = rates[:, (sampled_time >= STIM_START-.2) & (sampled_time < STIM_START)].mean(axis=1)
        during = rates[:, (sampled_time >= STIM_END-.2) & (sampled_time < STIM_END)].mean(axis=1)
        delta = during - before
        for i, center in enumerate(STIM_CENTERS):
            for j, body in enumerate(fc2.index):
                rows.append(dict(gain=gain, center_deg=center, bodyId=body, stimulated=selected[i,j],
                                 distance_deg=distance[i,j], baseline_rate=before[i,j],
                                 stimulation_rate=during[i,j], rate_change=delta[i,j]))
        activities[f"fc2_g{gain:g}"] = rates
        activities[f"fb5a_g{gain:g}"] = fb5a
    data = pd.DataFrame(rows)
    data.to_csv(output / "stimulation_cells.csv", index=False)
    data["distance_bin_deg"] = np.minimum(180, np.ceil(data.distance_deg / 30) * 30)
    data.groupby(["gain", "stimulated", "distance_bin_deg"], as_index=False).agg(
        mean_change=("rate_change", "mean"), median_change=("rate_change", "median"),
        mean_baseline=("baseline_rate", "mean"), samples=("rate_change", "size")).to_csv(
        output / "stimulation_distance_summary.csv", index=False)
    np.savez_compressed(output / "stimulation_rates.npz", time_s=sampled_time, centers_deg=STIM_CENTERS,
                        body_ids=fc2.index.to_numpy(), stimulated=selected, **activities)


@torch.inference_mode()
def run(training, survey, goal_input, anatomy, fitted, output, checkpoint_update=None):
    training, survey, goal_input, anatomy, fitted = (Path(p).resolve() for p in
                                                    (training, survey, goal_input, anatomy, fitted))
    paths = (training, survey, goal_input, anatomy, fitted)
    hashes = {str(p): digest(p / "manifest.json") for p in paths}
    tm, sm, gm, am, fm = [verify_bundle(p) for p in paths]
    if (tm["kind"] != "home_vector_training_v1" or sm["kind"] != "home_vector_pfl3_anatomy_v1"
            or gm["kind"] != "home_vector_fc2_goal_input_v1" or am["kind"] != "home_vector_fb5a_audit_v1"
            or fm["kind"] != "home_vector_fc2_connection_assay_v1"
            or tm["settings"]["source_manifest_sha256"] != sm["settings"]["source_manifest_sha256"]
            or gm["settings"]["inputs"].get(str(survey)) != hashes[str(survey)]
            or am["settings"]["survey_manifest_sha256"] != hashes[str(survey)]
            or am["settings"]["goal_input_manifest_sha256"] != hashes[str(goal_input)]
            or any(fm["settings"]["inputs"].get(str(p)) != hashes[str(p)] for p in paths[:3])):
        raise ValueError("Require matching verified training, anatomy, goal and coefficient bundles.")
    torch.set_num_threads(1)
    network, circuit, dt, checkpoint = replay.decoded.load_return_network(training, checkpoint_update)
    if checkpoint != fm["settings"]["checkpoint"]:
        raise ValueError("Feedforward fit must use the same frozen checkpoint.")
    network.eval()
    frozen = {name: tensor.clone() for name, tensor in network.state_dict().items()}
    fc2, edges, anatomical = replay.prepare_contacts(circuit, survey, goal_input)
    fb5a, feedback_edges, matrix = feedback_weights(fc2, anatomy)
    weights = feedforward_weights(circuit, fc2, edges, anatomical[network.input_size:], fitted)
    output, record = begin(output, "home_vector_fb5a_feedback_v1", inputs=hashes, checkpoint=checkpoint,
                           gains=GAINS, input_modes=INPUT_MODES, neural_dt_s=dt, sample_s=replay.SAMPLE_S,
                           bias=replay.BIAS, tau_s=replay.TAU_S, stimulation_centers_deg=STIM_CENTERS.tolist(),
                           stimulation_width_deg=STIM_WIDTH, stimulation_start_s=STIM_START,
                           stimulation_end_s=STIM_END, stimulation_duration_s=STIM_DURATION,
                           stimulation_drive=STIM_AMPLITUDE, stimulation_tonic_drive=TONIC_DRIVE,
                           feedback="FC2 to FB5A positive unit coefficient; FB5A to FC2 negative swept gain",
                           fc2_recurrence=False, fb5a_recurrence=False, home_feedback=False)
    record["analysis_sha256"] = {Path(f).name: digest(f) for f in
                                 (__file__, replay.__file__, replay.paths.__file__, replay.decoded.__file__)}
    try:
        feedback_edges.to_csv(output / "feedback_edges.csv", index=False)
        fc2.to_csv(output / "fc2_cells.csv")
        fb5a.to_csv(output / "fb5a_cells.csv")
        stimulate(matrix, fc2, dt, output, network.D.dtype)
        print("Completed stimulation", flush=True)
        tables, errors = [], []
        for suite, labels, protocols in replay.protocols():
            samples = [sample_protocol(p, dt) for p in protocols]
            pfn = network.D.new_tensor(np.stack([encode(circuit, controls) for controls, _ in samples]))
            predicted, rates = network(pfn, dt)
            indices = np.arange(0, pfn.shape[1], round(replay.SAMPLE_S / dt))
            controls = np.stack([c[indices] for c, _ in samples])
            target = np.stack([t[indices] for _, t in samples])
            time = indices * dt
            if suite == "matched_histories":
                shared = controls.reshape(len(replay.HEADINGS_DEG), len(replay.HISTORIES), len(time), 3)
                shared = shared[:, :, time >= replay.SHARED_START_S]
                np.testing.assert_array_equal(shared, np.broadcast_to(shared[:, :1], shared.shape))
            prior_suite = "test" if suite == "rotated_paths" else suite
            with np.load(fitted / f"{prior_suite}_rates.npz") as prior:
                np.testing.assert_array_equal(target, prior["targets"])
                np.testing.assert_array_equal(fc2.index.to_numpy(), prior["body_ids"])
                np.testing.assert_allclose(predicted[:, indices].numpy(), prior["decoded"], atol=1e-6)
                activities, fb5a_activity = {}, {}
                for name, w in weights.items():
                    drive = rates @ rates.new_tensor(w)
                    for gain in GAINS:
                        condition = f"{name}_g{gain:g}"
                        activities[condition], fb5a_activity[condition] = simulate(drive, matrix, gain, dt, len(fc2))
                        if gain == 0.:
                            np.testing.assert_allclose(activities[condition], prior[name], rtol=2e-5, atol=2e-5)
                        print(f"Completed {suite} {condition}", flush=True)
            traces, reference = replay.evaluate(suite, labels, time, controls, target, predicted[:, indices].numpy(),
                                                activities, fc2)
            tables.append(traces)
            valid = np.linalg.norm(target, axis=-1) >= 1.
            for name, activity in activities.items():
                errors.append(dict(suite=suite, condition=name,
                                   activity_rmse=np.sqrt(np.mean((activity[valid] - reference[valid]) ** 2)),
                                   mean_fb5a_rate=fb5a_activity[name][valid].mean(),
                                   fraction_fc2_silent=np.mean(activity[valid] < 1e-8)))
            np.savez_compressed(output / f"{suite}_rates.npz", time_s=time, controls=controls, targets=target,
                                body_ids=fc2.index.to_numpy(), fb5a_ids=fb5a.index.to_numpy(),
                                decoded=predicted[:, indices].numpy(), spatial_reference=reference,
                                **activities, **{f"fb5a_{k}": v for k, v in fb5a_activity.items()})
            write_json(output / f"{suite}_protocols.json",
                       [dict(**label, protocol=p) for label, p in zip(labels, protocols, strict=True)])
        traces = pd.concat(tables, ignore_index=True)
        traces.to_csv(output / "fc2_phase_traces.csv", index=False)
        replay.summarize(traces).to_csv(output / "fc2_phase_summary.csv", index=False)
        pd.DataFrame(errors).to_csv(output / "activity_errors.csv", index=False)
        replay.matched_history_separation(traces).to_csv(output / "matched_history_separation.csv", index=False)
        for name, tensor in network.state_dict().items():
            torch.testing.assert_close(tensor, frozen[name], rtol=0, atol=0)
        for path, sha in hashes.items():
            verify_bundle(path)
            if digest(Path(path) / "manifest.json") != sha:
                raise ValueError("A feedback input changed during evaluation.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    for name in ("survey", "goal-input", "anatomy", "fitted", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint-update", type=int)
    args = parser.parse_args()
    run(args.training, args.survey, args.goal_input, args.anatomy, args.fitted, args.output, args.checkpoint_update)


if __name__ == "__main__":
    main()
