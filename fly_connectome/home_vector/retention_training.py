from .analysis.displacement_retention import prefixes
from .diverse_returns import sampling_weights, stratum
from .model import HomeVectorNetwork, objective
from .__main__ import batch

import numpy as np
import torch


def probe_records(family):
    """Build four histories followed by the same movement."""
    histories = prefixes()
    names = ("rest", "forward_4mm", "right_4mm", "closed_square")
    reference_heading = histories["rest"][0][1]
    prefix_duration = histories["rest"][-1][0]
    heading_shift = family["heading_deg"] - reference_heading

    continuation = [
        [time + prefix_duration, heading, forward, right]
        for time, heading, forward, right in family["protocol"]
    ]

    records = []
    for name in names:
        history = [
            [time, (heading + heading_shift) % 360.0, forward, right]
            for time, heading, forward, right in histories[name][:-1]
        ]
        records.append({"history": name, "protocol": history + continuation})
    return records


def make_probe_families(split, duration_s=16.0):
    """Build shared continuations for one experiment split."""
    heading_offset = {"train": 11.25, "validation": 16.875, "test": 33.75}[split]
    families = []

    for index in range(8):
        heading = heading_offset + 45.0 * index
        speed = 0.75 if index < 4 else 1.25
        forward, right = (speed, 0.0) if index % 4 < 2 else (0.0, speed)
        turn = 1 if index % 2 == 0 else -1
        sides = (4, 5, 6)[index % 3]

        polygon = [
            [
                float(time),
                (heading + turn * side * 360.0 / sides) % 360.0,
                forward,
                right,
            ]
            for side, time in enumerate(np.arange(0.0, duration_s, 2.0))
        ]

        for kind, protocol in (
            ("pause", [[0.0, heading, 0.0, 0.0]]),
            ("straight", [[0.0, heading, forward, right]]),
            ("polygon", polygon),
        ):
            protocol.append([duration_s, protocol[-1][1], 0.0, 0.0])
            families.append(
                {
                    "family": f"{split}_{index}_{kind}",
                    "split": split,
                    "kind": kind,
                    "heading_deg": heading,
                    "protocol": protocol,
                }
            )

    return families


def probe_objective(
    network, pfn, target, mask, dt, scale_mm, start_step, sample_stride, pair_weight
):
    """Score one four-history probe family during training."""
    prediction, rates = network(pfn, dt)
    base_loss, terms = objective(prediction, target, rates, mask, scale_mm, network)
    pair_loss = paired_retention_loss(prediction, target, start_step, sample_stride)
    total = base_loss + pair_weight * pair_loss
    return total, {**terms, "pair": pair_loss}


def paired_retention_loss(prediction, target, start_step, sample_stride):
    """Score three history differences against the waiting reference."""
    prediction = prediction[:, start_step::sample_stride]
    target = target[:, start_step::sample_stride]

    predicted_difference = prediction[1:] - prediction[:1]
    correct_difference = target[1:] - target[:1]

    error = (predicted_difference - correct_difference) / 4.0
    return error.square().sum(dim=-1).mean()


def iter_matched_batches(
    circuit,
    ordinary_rows,
    probe_families,
    *,
    dt,
    ordinary_scale_mm,
    target_energy_mm2,
    updates,
    ordinary_batch_size,
    seed,
    device="cpu",
):
    """Yield the ordinary and probe tensors shared by both arms."""
    rng = np.random.default_rng(seed)
    probabilities = sampling_weights(ordinary_rows)

    for _ in range(updates):
        indices = rng.choice(
            len(ordinary_rows), size=ordinary_batch_size, p=probabilities
        )
        records = [ordinary_rows[index] for index in indices]
        ordinary = batch(circuit, records, dt, device, torch.float32)
        ordinary_weights = ordinary[1].new_tensor(
            [ordinary_scale_mm**2 / target_energy_mm2[stratum(row)] for row in records]
        )

        family = probe_families[int(rng.integers(len(probe_families)))]
        probe = batch(circuit, probe_records(family), dt, device, torch.float32)

        yield ordinary, ordinary_weights, probe


def train_matched(
    circuit,
    initial_state,
    update_batches,
    *,
    dt,
    ordinary_scale_mm,
    probe_scale_mm,
    pair_weight,
    probe_fraction,
    device="cpu",
):
    """Run both arms on the same sequence of ordinary and probe batches."""
    networks = {
        name: HomeVectorNetwork(circuit).to(device) for name in ("control", "active")
    }
    for network in networks.values():
        network.load_state_dict(initial_state)

    optimizers = {
        name: torch.optim.Adam(network.parameters(), lr=0.001)
        for name, network in networks.items()
    }
    pair_weights = {"control": 0.0, "active": pair_weight}
    start_step = round(4.0 / dt)
    sample_stride = round(0.1 / dt)
    history = []

    for step, (ordinary, ordinary_weights, probe) in enumerate(update_batches, start=1):
        ordinary_pfn, ordinary_target, ordinary_mask = ordinary
        probe_pfn, probe_target, probe_mask = probe
        log = {"update": step}

        for name, network in networks.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)

            prediction, rates = network(ordinary_pfn, dt)
            ordinary_loss, _ = objective(
                prediction,
                ordinary_target,
                rates,
                ordinary_mask,
                ordinary_scale_mm,
                network,
                trajectory_weights=ordinary_weights,
            )
            assert torch.isfinite(ordinary_loss)
            ((1.0 - probe_fraction) * ordinary_loss).backward()
            ordinary_value = ordinary_loss.item()
            del prediction, rates, ordinary_loss

            probe_loss, terms = probe_objective(
                network,
                probe_pfn,
                probe_target,
                probe_mask,
                dt,
                probe_scale_mm,
                start_step,
                sample_stride,
                pair_weights[name],
            )
            assert torch.isfinite(probe_loss)
            (probe_fraction * probe_loss).backward()

            norm = torch.nn.utils.clip_grad_norm_(
                network.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            network.project_parameters()
            log[name] = {
                "ordinary_loss": ordinary_value,
                "probe_loss": probe_loss.item(),
                "pair_loss": terms["pair"].item(),
                "gradient_norm": norm.item(),
            }
        history.append(log)
    return networks, history
