"""Fit a shared linear displacement-difference readout on frozen standard states."""

import argparse
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..__main__ import begin, fail, finish
from ..data import digest, encode, sample_protocol, write_json
from ..model import HomeVectorNetwork
from .displacement_retention import prefixes
from .reliable_evaluation import csv_rows
from .sugar_retrained_loops import load_selected_models


PAIR_NAMES = ("forward_4mm", "right_4mm", "closed_square")
DURATION_S = 64.
SAMPLE_S = .1
RIDGE_GRID = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1.)


def probe_design():
    """Hold out whole prefix headings and continuation protocols together."""
    design = []
    for split, start, sides, period, speed in (
        ("train", 0., 4, 8., .8),
        ("validation", 22.5, 5, 10., 1.0),
        ("test", 67.5, 6, 12., 1.2),
    ):
        for index in range(4):
            heading = start + 90. * index
            sign = 1 if index % 2 == 0 else -1
            vf, vr = (speed, 0.) if index < 2 else (0., speed)
            recipes = {
                "pause": [[0., heading, 0., 0.]],
                "straight": [[0., heading, vf, vr]],
                "polygon": [[float(t), (heading + sign * j * 360. / sides) % 360., vf, vr]
                            for j, t in enumerate(np.arange(0., DURATION_S, period / sides))],
            }
            for kind, recipe in recipes.items():
                recipe.append([DURATION_S, recipe[-1][1], 0., 0.])
                design.append(dict(family=f"{split}_{index}_{kind}", split=split,
                                   kind=kind, heading_deg=heading, protocol=recipe))
    return design


@torch.no_grad()
def replay(net, circuit, family, dt):
    heading = family["heading_deg"]
    names = ("rest", *PAIR_NAMES)
    histories = prefixes()
    prefix_arrays = []
    for name in names:
        protocol = [[time, (angle + heading - 45.) % 360., forward, right]
                    for time, angle, forward, right in histories[name]]
        prefix_arrays.append(sample_protocol(protocol, dt))
    encoded_prefixes = [encode(circuit, controls) for controls, _ in prefix_arrays]
    _, prefix_rates = net(torch.tensor(np.stack(encoded_prefixes), dtype=torch.float32), dt)
    initial = prefix_rates[:, -1]
    anchors = np.stack([target[-1] for _, target in prefix_arrays])
    controls, continuation = sample_protocol(family["protocol"], dt)
    shared = torch.tensor(encode(circuit, controls), dtype=torch.float32)
    _, rates = net(shared.expand(len(names), -1, -1), dt, initial=initial)
    torch.testing.assert_close(rates[:, 0], initial, atol=0, rtol=0)

    stride = round(SAMPLE_S / dt)
    np.testing.assert_allclose(stride * dt, SAMPLE_S, atol=1e-12, rtol=0)
    time = np.arange(0, len(controls), stride) * dt
    target = anchors[:, None, :] + continuation[None, ::stride, :]
    delta_target = target[1:] - target[:1]
    offset = anchors[1:] - anchors[:1]
    np.testing.assert_allclose(delta_target, np.broadcast_to(offset[:, None], delta_target.shape),
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(offset, axis=-1), [4., 4., 0.],
                               atol=1e-10, rtol=0)
    rates = rates[:, ::stride].numpy().astype(float)
    delta_rates = rates[1:] - rates[:1]
    # Applying the checkpoint's weights directly cancels the shared intercept
    # without subtracting separately rounded float32 predictions.
    original = delta_rates @ net.D.numpy().T
    return time, delta_rates, offset, original


def vector_rmse(prediction, target):
    return float(np.sqrt(np.mean(np.sum((prediction - target) ** 2, axis=-1))))


def fit_readout(train, train_target, validation, validation_target):
    """Select one ridge readout on validation families, without a bias term."""
    train = train.reshape(-1, train.shape[-1])
    train_target = train_target.reshape(-1, 2)
    u, singular, vh = np.linalg.svd(train, full_matrices=False)
    projected = u.T @ train_target
    candidates = []
    for relative in RIDGE_GRID:
        penalty = relative * singular[0] ** 2
        weights = vh.T @ ((singular / (singular ** 2 + penalty))[:, None] * projected)
        score = vector_rmse(validation @ weights, validation_target)
        candidates.append((relative, score, weights))
    selected, _, weights = min(candidates, key=lambda row: row[1])
    return weights, selected, [dict(relative_ridge=r, validation_rmse_mm=s)
                               for r, s, _ in candidates]


def summarize(time, features, target, predictions):
    rows = []
    for pair_type, pairs in (("4mm_offset", slice(0, 2)), ("same_home", slice(2, 3))):
        for window, mask in (
            ("all", np.ones(len(time), dtype=bool)),
            ("0_to_4s", time < 4.),
            ("4_to_16s", (time >= 4.) & (time < 16.)),
            ("16_to_32s", (time >= 16.) & (time < 32.)),
            ("32_to_64s", time >= 32.),
            ("endpoint", time == time[-1]),
        ):
            correct = target[:, pairs, mask]
            for name, prediction in predictions.items():
                estimated = prediction[:, pairs, mask]
                row = dict(pair_type=pair_type, window=window, decoder=name,
                           rmse_mm=vector_rmse(estimated, correct),
                           mean_predicted_x_mm=float(estimated[..., 0].mean()),
                           mean_predicted_y_mm=float(estimated[..., 1].mean()),
                           mean_state_distance=float(np.linalg.norm(features[:, pairs, mask],
                                                                    axis=-1).mean()),
                           mean_signed_gain=None, orthogonal_rmse_mm=None)
                if pair_type == "4mm_offset":
                    gain = np.sum(estimated * correct, axis=-1) / 16.
                    row.update(mean_signed_gain=float(gain.mean()),
                               orthogonal_rmse_mm=vector_rmse(estimated, gain[..., None] * correct))
                rows.append(row)
    return rows


def plot_heldout(path, time, kinds, target, predictions):
    fig, axes = plt.subplots(2, 3, sharex=True, sharey="row", figsize=(11, 5),
                             layout="constrained")
    for col, kind in enumerate(("pause", "straight", "polygon")):
        mask = kinds == kind
        correct = target[mask, :2]
        axes[0, col].set_title(kind.capitalize())
        for name, color, style in (("original", "tab:blue", "-"), ("refit", "tab:orange", "-"),
                                   ("zero", "0.55", ":")):
            estimated = predictions[name][mask, :2]
            gain = (estimated * correct).sum(-1).mean(axis=(0, 1)) / 16.
            rmse = np.sqrt(((estimated - correct) ** 2).sum(-1).mean(axis=(0, 1)))
            axes[0, col].plot(time, gain, color=color, ls=style, label=name.capitalize())
            axes[1, col].plot(time, rmse, color=color, ls=style)
        axes[0, col].axhline(1., color="0.25", ls="--", lw=.9)
        axes[1, col].set_xlabel("Time under shared input (s)")
    axes[0, 0].set_ylabel("Mean signed gain\n(ideal = 1)")
    axes[1, 0].set_ylabel("Vector difference RMSE (mm)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Held-out 4 mm displacement differences · same frozen recurrent states")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze(training, output):
    training, output = Path(training).resolve(), Path(output).resolve()
    if output.is_relative_to(training) or training.is_relative_to(output):
        raise ValueError("Output overlaps the frozen training archive.")
    manifest_hash = digest(training / "manifest.json")
    models, circuit, _, config, selection = load_selected_models(training)
    dt = config["dt_s"]
    net = HomeVectorNetwork(circuit)
    net.load_state_dict(models["original"].state_dict())
    net.eval()
    torch.set_num_threads(1)
    design = probe_design()
    output, record = begin(output, "home_vector_retention_decoder_v1",
                           source=str(training), source_manifest_sha256=manifest_hash,
                           fit="one shared through-origin linear readout")
    try:
        shutil.copyfile(__file__, output / "retention_decoder.py")
        write_json(output / "design.json", dict(families=design, pair_names=PAIR_NAMES, dt_s=dt,
                   sample_s=SAMPLE_S, selection=selection["original"],
                   fitting_pairs=PAIR_NAMES[:2], same_home_control="test only",
                   prefix_protocols_at_45_deg=prefixes(), relative_ridge_grid=RIDGE_GRID))
        time, features, offsets, original = map(np.stack, zip(
            *(replay(net, circuit, family, dt) for family in design)))
        np.testing.assert_array_equal(time, np.broadcast_to(time[0], time.shape))
        time = time[0]
        target = np.broadcast_to(offsets[:, :, None, :], original.shape)
        split = np.array([family["split"] for family in design])
        train, val, test = (split == name for name in ("train", "validation", "test"))
        weights, selected, candidates = fit_readout(features[train, :2], target[train, :2],
                                                    features[val, :2], target[val, :2])
        prediction = features @ weights
        np.savez_compressed(output / "probes.npz", time_s=time, split=split,
                            family=np.array([f["family"] for f in design]), pair_names=PAIR_NAMES,
                            delta_rates=features, target_offset_mm=offsets,
                            original_mm=original, refit_mm=prediction,
                            original_weights=net.D.detach().numpy().T, refit_weights=weights,
                            neuron_ids=np.array(circuit.dynamic_ids))
        predictions = {"original": original[test], "refit": prediction[test],
                       "zero": np.zeros_like(original[test])}
        rows = []
        kind = np.array([f["kind"] for f in design])[test]
        for name, mask in (("pooled", np.ones(test.sum(), dtype=bool)),
                           *((name, kind == name) for name in ("pause", "straight", "polygon"))):
            rows.extend(dict(continuation=name, **row) for row in
                        summarize(time, features[test][mask], target[test][mask],
                                  {key: value[mask] for key, value in predictions.items()}))
        csv_rows(output / "test_metrics.csv", rows)
        plot_heldout(output / "heldout_timecourse.png", time, kind, target[test], predictions)
        write_json(output / "fit.json", dict(selected_relative_ridge=selected, candidates=candidates,
                   original_weight_norm=float(np.linalg.norm(net.D.detach().numpy())),
                   refit_weight_norm=float(np.linalg.norm(weights))))
        finish(output, record)
    except BaseException as error:
        fail(output, record, error)
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path,
                        default=Path("results/cx-sugar-reliable-return-training-seed0-20261113"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(analyze(args.training, args.output).resolve())


if __name__ == "__main__":
    main()
