"""Open-loop PFL3 steering benchmark using the common home-vector firing model."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..__main__ import begin, fail, finish
from ..data import Circuit, digest, verify_bundle, write_json
from ..model import HomeVectorNetwork
from . import pfl3_steering


DT_S = .0025
TAU_S = .1
SETTLE_S = 1.
GOALS = np.arange(0., 360., 22.5)
ERRORS = np.arange(-180., 180., 5.)


def prepare(survey, pb_audit, goal_input):
    """Build the clamped-input steering subcircuit, with no recurrent PFL3 edges."""
    epg = pd.read_csv(pb_audit / "epg_heading_map.csv")
    delta = pd.read_csv(pb_audit / "delta7_heading_map.csv")
    fc2 = pd.read_csv(goal_input / "fc2_preferred_angles.csv")
    pairs = pd.read_csv(goal_input / "pfl3_goal_angles.csv")
    inputs = pd.concat([
        epg[["bodyId", "type"]].assign(preferred_deg=epg.heading_deg, modulation=1., signal="heading"),
        delta[["bodyId"]].assign(type="Delta7", preferred_deg=delta.epg_input_peak_deg,
                                modulation=delta.epg_input_modulation, signal="heading"),
        fc2[["bodyId", "type"]].assign(preferred_deg=fc2.spatial_preferred_deg,
                                     projection_preferred_deg=fc2.projection_preferred_deg,
                                     modulation=1., signal="goal"),
    ], ignore_index=True)
    targets = pd.DataFrame(dict(bodyId=np.r_[pairs.left_body, pairs.right_body],
                                lal_output_side=np.repeat(["L", "R"], 12),
                                functional_column=np.tile(pairs.published_column, 2),
                                goal_preferred_deg=np.tile(pairs.goal_preferred_deg, 2)))
    # PB-specific contacts reproduce the heading audit. FC2 uses the same
    # whole-pair contacts as the goal-bearing input benchmark.
    pb = pd.read_csv(pb_audit / "compass_contacts.csv")
    pb = pb.loc[pb.bodyId_post.isin(targets.bodyId)].copy()
    pb["contacts"] = pb.roiInfo.map(lambda v: json.loads(v).get("PB", {}).get("post", 0))
    matrix = pd.read_csv(survey / "goal_to_pfl3_matrix.csv", index_col=0)
    matrix.columns = matrix.columns.astype(int)
    fc = matrix.stack().rename("contacts").reset_index()
    fc.columns = ["bodyId_pre", "bodyId_post", "contacts"]
    edges = pd.concat([pb[["bodyId_pre", "bodyId_post", "contacts"]], fc], ignore_index=True)
    edges = edges.loc[edges.contacts.gt(0)].copy()
    inputs = inputs.set_index("bodyId")
    targets = targets.set_index("bodyId")
    edges["source_type"] = edges.bodyId_pre.map(inputs.type)
    if (edges.source_type.isna().any() or not edges.bodyId_post.isin(targets.index).all()
            or edges.duplicated(["bodyId_pre", "bodyId_post"]).any()):
        raise ValueError("Steering contacts disagree with the prescribed identities.")
    # Same projection normalization as the existing trained home-vector circuit.
    edges["denominator"] = edges.groupby("source_type").contacts.transform("sum") / len(targets)
    edges["target_type"] = "PFL3"
    edges["sign"] = np.where(edges.source_type.eq("Delta7"), -1., 1.)
    pre = {body: i for i, body in enumerate(inputs.index)}
    post = {body: i for i, body in enumerate(targets.index)}
    circuit_edges = [dict(pre=pre[e.bodyId_pre], post=post[e.bodyId_post], contacts=int(e.contacts),
                          denominator=e.denominator, source_type=e.source_type, target_type=e.target_type)
                     for e in edges.itertuples(index=False)]
    # The movement encoder's angle fields are unused because these input cells
    # have their own heading/goal prescription stored in the input table.
    circuit = Circuit(inputs.index.tolist(), inputs.type.tolist(), targets.index.tolist(),
                      ["PFL3"] * len(targets), [None] * len(inputs), [None] * len(inputs), circuit_edges)
    return circuit, inputs, targets, edges


def prescription_parameters(inputs, scheme):
    preferred = inputs.preferred_deg.to_numpy().copy()
    is_goal = inputs.signal.eq("goal").to_numpy()
    if scheme == "projection":
        preferred[is_goal] = inputs.loc[is_goal, "projection_preferred_deg"]
    return preferred, inputs.modulation.to_numpy(), is_goal


def prescribed_rates(heading, goal, preferred, modulation, is_goal):
    angle = np.where(is_goal, np.asarray(goal)[..., None], np.asarray(heading)[..., None])
    return .5 * (1 + modulation * np.cos(np.deg2rad(angle - preferred)))


def prescribe(inputs, heading, goal, scheme):
    return prescribed_rates(heading, goal, *prescription_parameters(inputs, scheme))


@torch.inference_mode()
def evaluate(network, inputs, heading, goal, scheme, bias, delta_gain):
    network.bias.fill_(bias)
    network.a.copy_(network.a_initial)
    network.a[network.a_initial < 0] *= delta_gain
    rates = torch.as_tensor(prescribe(inputs, heading, goal, scheme), dtype=network.a.dtype)
    steps = round(SETTLE_S / DT_S)
    trajectory = rates[:, None, :].expand(-1, steps + 1, -1)
    _, response = network(trajectory, DT_S)
    drive = rates @ network.weights()[:network.input_size]
    expected = torch.relu(network.bias[network.type_index] + drive)
    # Constant-input exponential Euler has a closed form. Test the actual
    # numerical rollout against it and use the simulated final sample.
    factor = 1 - torch.exp(-SETTLE_S / network.tau[network.type_index])
    torch.testing.assert_close(response[:, -1], expected * factor, rtol=1e-10, atol=1e-10)
    return response[:, -1].numpy(), drive.numpy()


def score(error, left, right, reference_delta):
    delta = right - left
    informative = (abs(error) >= 15) & (abs(error) <= 165)
    nonzero = abs(delta) > 1e-12
    return dict(correct_turn_fraction=np.mean(np.sign(delta[informative]) == np.sign(error[informative])),
                nonzero_turn_fraction=np.mean(nonzero[informative]),
                reference_correlation=np.corrcoef(delta, reference_delta)[0, 1] if np.std(delta) else None,
                mean_abs_aligned_imbalance=np.mean(abs(delta[error == 0])),
                max_abs_imbalance=np.max(abs(delta)),
                mean_total_activity=np.mean(left + right))


def equilibrium_error(errors, imbalance):
    """Nearest attracting zero of R-L, interpolated between sampled errors."""
    roots = []
    for i in range(len(errors) - 1):
        a, b = imbalance[i:i + 2]
        if a <= 0 <= b and b > a:
            roots.append(errors[i] - a * (errors[i + 1] - errors[i]) / (b - a))
    return min(roots, key=abs) if roots else None


def plot(output, table, reference):
    conditions = table[["scheme", "bias", "delta_gain"]].drop_duplicates().itertuples(index=False)
    conditions = list(conditions)
    fig, axes = plt.subplots(len(conditions), 2, figsize=(11, 3.1 * len(conditions)), squeeze=False,
                             layout="constrained")
    for (scheme, bias, gain), (ax, heat) in zip(conditions, axes, strict=True):
        rows = table.loc[table.scheme.eq(scheme) & table.bias.eq(bias) & table.delta_gain.eq(gain)]
        max_delta = rows.right_minus_left.abs().max()
        # Show a normalized mean response and the spread over different goals.
        for name, color in (("left", "tab:blue"), ("right", "tab:orange")):
            summary = rows.groupby("heading_error_deg")[f"{name}_sum"].mean()
            ax.plot(summary.index, summary, label=f"{name.capitalize()} LAL", color=color)
        ax2 = ax.twinx()
        avg = rows.groupby("heading_error_deg").right_minus_left.mean()
        ref = reference.groupby("heading_error_deg").right_minus_left.mean()
        if max_delta > 0:
            ax2.plot(avg.index, avg / max_delta, color="black", label="Model R−L")
        ax2.plot(ref.index, ref / reference.right_minus_left.abs().max(), color="gray", ls="--", label="Published R−L")
        ax2.set(ylabel="Scaled imbalance", ylim=(-1.1, 1.1))
        ax.set(title=f"{scheme}, bias {bias:g}, Delta7 gain {gain:g}", xlabel="Heading error (°)", ylabel="Population activity")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax2.legend(loc="lower right", fontsize=8, frameon=False)
        ax.grid(alpha=.18)
        grid = rows.pivot(index="goal_bearing_deg", columns="heading_error_deg", values="right_minus_left")
        bound = max(max_delta, 1e-12)
        im = heat.imshow(grid, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-bound, vmax=bound,
                         extent=(-182.5, 177.5, -11.25, 348.75))
        heat.set(title="Steering imbalance across goals", xlabel="Heading error (°)", ylabel="Goal bearing (°)")
        fig.colorbar(im, ax=heat, label="Right − left (model units)")
    fig.savefig(output / "pfl3_neural_heading_sweep.png", dpi=160)
    plt.close(fig)


def run(survey, pb_audit, goal_input, output, schemes=("spatial", "projection"), biases=(.1,), delta_gains=(1.,)):
    survey, pb_audit, goal_input = (Path(p).resolve() for p in (survey, pb_audit, goal_input))
    hashes = {str(p): digest(p / "manifest.json") for p in (survey, pb_audit, goal_input)}
    sm, pm, gm = [verify_bundle(p) for p in (survey, pb_audit, goal_input)]
    if (sm["kind"] != "home_vector_pfl3_anatomy_v1" or pm["kind"] != "home_vector_pb_heading_audit_v1"
            or gm["kind"] != "home_vector_fc2_goal_input_v1"
            or pm["settings"]["survey_manifest_sha256"] != hashes[str(survey)]
            or any(gm["settings"]["inputs"].get(str(p)) != hashes[str(p)] for p in (survey, pb_audit))):
        raise ValueError("Require the matching verified anatomical, PB and goal-input bundles.")
    if (not schemes or not set(schemes) <= {"spatial", "projection"}
            or not biases or not np.isfinite(biases).all() or not delta_gains
            or not np.isfinite(delta_gains).all() or min(delta_gains) < 0):
        raise ValueError("Invalid prescription, bias or Delta7 gain.")
    circuit, inputs, targets, edges = prepare(survey, pb_audit, goal_input)
    output, record = begin(output, "home_vector_pfl3_neural_steering_v1", inputs=hashes,
                           schemes=schemes, biases=biases, delta_gains=delta_gains,
                           dt_s=DT_S, tau_s=TAU_S, settle_s=SETTLE_S,
                           goal_bearings_deg=GOALS.tolist(), heading_errors_deg=ERRORS.tolist(),
                           normalization="each source type's contacts / mean contacts per PFL3 target",
                           recurrence=False, delta7_sign=-1)
    try:
        torch.set_num_threads(1)
        network = HomeVectorNetwork(circuit, dtype=torch.float64, recurrence=False)
        network.eval()
        with torch.no_grad():
            network.a_initial.copy_(torch.tensor(edges.sign.to_numpy(), dtype=network.a.dtype))
            network.tau.fill_(TAU_S)
        write_json(output / "circuit.json", circuit.as_dict())
        inputs.to_csv(output / "prescribed_inputs.csv")
        targets.to_csv(output / "pfl3_targets.csv")
        edges.to_csv(output / "steering_edges.csv", index=False)
        goal, error = (a.ravel() for a in np.meshgrid(GOALS, ERRORS, indexing="ij"))
        heading = pfl3_steering.wrap_degrees(goal - error)
        # Same shared reference-frame rotation as the FC2 assignment.
        alignment = pd.read_csv(goal_input / "heading_alignment_candidates.csv")
        rotation = alignment.loc[alignment.heading_rmse_deg.idxmin(), "rotation_deg"]
        ref_l, ref_r = pfl3_steering.pfl3_rates(heading - rotation, goal - rotation)
        reference = pd.DataFrame(dict(goal_bearing_deg=goal, heading_error_deg=error,
                                      left_sum=ref_l.sum(axis=1), right_sum=ref_r.sum(axis=1)))
        reference["right_minus_left"] = reference.right_sum - reference.left_sum
        reference.to_csv(output / "published_reference.csv", index=False)
        write_json(output / "published_reference_summary.json", score(
            error, reference.left_sum.to_numpy(), reference.right_sum.to_numpy(),
            reference.right_minus_left.to_numpy()))
        table, summaries, cells, by_goal = [], [], [], []
        for scheme in schemes:
            for bias in biases:
                for gain in delta_gains:
                    rates, drive = evaluate(network, inputs, heading, goal, scheme, bias, gain)
                    left, right = rates[:, :12].sum(axis=1), rates[:, 12:].sum(axis=1)
                    settings = dict(scheme=scheme, bias=bias, delta_gain=gain)
                    summaries.append(dict(**settings, **score(error, left, right, reference.right_minus_left.to_numpy()),
                                          inactive_cell_fraction=np.mean(rates == 0)))
                    for bearing in GOALS:
                        take = goal == bearing
                        by_goal.append(dict(**settings, goal_bearing_deg=bearing,
                                            **score(error[take], left[take], right[take], reference.right_minus_left.to_numpy()[take]),
                                            attracting_zero_error_deg=equilibrium_error(error[take], (right-left)[take])))
                    table.append(pd.DataFrame(dict(**settings, goal_bearing_deg=goal, heading_deg=heading,
                                                   heading_error_deg=error, left_sum=left, right_sum=right,
                                                   right_minus_left=right-left)))
                    cells.append(pd.DataFrame(dict(**settings, goal_bearing_deg=np.repeat(goal, 24),
                                                   heading_error_deg=np.repeat(error, 24), bodyId=np.tile(targets.index, len(goal)),
                                                   input_drive=drive.ravel(), rate=rates.ravel())))
        table = pd.concat(table, ignore_index=True)
        table.to_csv(output / "steering_sweep.csv", index=False)
        pd.concat(cells, ignore_index=True).to_csv(output / "pfl3_cell_responses.csv", index=False)
        pd.DataFrame(summaries).to_csv(output / "steering_summary.csv", index=False)
        pd.DataFrame(by_goal).to_csv(output / "goal_bearing_summary.csv", index=False)
        plot(output, table, reference)
        for path, sha in hashes.items():
            verify_bundle(path)
            if digest(Path(path) / "manifest.json") != sha:
                raise ValueError("Input bundle changed during steering benchmark.")
        record["analysis_sha256"] = {Path(file).name: digest(file) for file in (__file__, pfl3_steering.__file__)}
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("--pb-audit", type=Path, required=True)
    parser.add_argument("--goal-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schemes", nargs="+", choices=("spatial", "projection"), default=("spatial", "projection"))
    parser.add_argument("--biases", nargs="+", type=float, default=(.1,))
    parser.add_argument("--delta-gains", nargs="+", type=float, default=(1.,))
    args = parser.parse_args()
    run(args.survey, args.pb_audit, args.goal_input, args.output, args.schemes, args.biases, args.delta_gains)


if __name__ == "__main__":
    main()
