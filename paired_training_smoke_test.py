import json
from pathlib import Path

import torch

from fly_connectome.home_vector.__main__ import batch
from fly_connectome.home_vector.model import HomeVectorNetwork
from fly_connectome.home_vector.analysis.retention_decoder import probe_design
from fly_connectome.home_vector.analysis.sugar_retrained_loops import (
    load_selected_models,
)
from fly_connectome.home_vector.data import Circuit
from fly_connectome.home_vector.retention_training import (
    iter_matched_batches,
    make_probe_families,
    paired_retention_loss,
    probe_objective,
    probe_records,
    train_matched,
)

archive = Path("results/cx-sugar-reliable-return-training-seed0-20261113")
circuit = Circuit(**json.loads((archive / "circuit.json").read_text()))
family = next(
    row
    for row in probe_design()
    if row["split"] == "train" and row["kind"] == "polygon"
)

dt = 0.0025
start_step = round(4.0 / dt)
sample_stride = round(0.1 / dt)
pfn, target, mask = batch(circuit, probe_records(family), dt, "cpu", torch.float32)

# Every row receives exactly the same PFN input from 4 s onward.
shared = pfn[:, start_step:]
assert torch.equal(shared, shared[:1].expand_as(shared))
assert mask.bool().all()

# This family starts at heading 0°. Forward and rightward displacement
# produce home vectors pointing back along negative x and y, respectively.
difference = target[1:, start_step:] - target[:1, start_step:]
expected = target.new_tensor([[-4.0, 0.0], [0.0, -4.0], [0.0, 0.0]])
torch.testing.assert_close(
    difference,
    expected[:, None, :].expand_as(difference),
    atol=1e-5,
    rtol=0,
)

# A perfect readout gives zero pair loss. Collapsing all four predictions
# to the waiting row gives the 2/3 loss we calculated by hand.
assert paired_retention_loss(target, target, start_step, sample_stride).item() == 0.0
collapsed = target[:1].expand_as(target)
torch.testing.assert_close(
    paired_retention_loss(collapsed, target, start_step, sample_stride),
    target.new_tensor(2 / 3),
)

models, _, _, config, _ = load_selected_models(archive)
network = HomeVectorNetwork(circuit)
network.load_state_dict(models["original"].state_dict())

# Keep the full four-second history and the first two seconds
# of the shared continuation to make the gradient check quicker.
end_step = start_step + round(2.0 / dt) + 1
prediction, _ = network(pfn[:, :end_step], dt)
loss = paired_retention_loss(
    prediction, target[:, :end_step], start_step, sample_stride
)
assert torch.isfinite(loss)
loss.backward()

# network.a includes both PFN input edges and recurrent edges.
# A presynaptic index beyond the PFN inputs identified a recurrent edge.
assert network.a.grad is not None
assert network.D.grad is not None
recurrent_grad = network.a.grad[network.pre >= network.input_size]
decoder_grad = network.D.grad

for name, grad in (("recurrent edges", recurrent_grad), ("decoder", decoder_grad)):
    assert torch.isfinite(grad).all(), name
    assert (grad != 0).any(), name
    print(f"{name} gradient norm: {grad.norm().item():.6g}")

print(f"Pair loss on model predictions: {loss.item():.6g}")

initial_state = models["original"].state_dict()
probe_pfn = pfn[:, :end_step]
probe_target = target[:, :end_step]
probe_mask = mask[:, :end_step]


def run_probe_update(pair_weight):
    arm = HomeVectorNetwork(circuit)
    arm.load_state_dict(initial_state)
    optimizer = torch.optim.Adam(arm.parameters(), lr=0.001)
    optimizer.zero_grad(set_to_none=True)

    loss, terms = probe_objective(
        arm,
        probe_pfn,
        probe_target,
        probe_mask,
        dt,
        scale_mm=4.0,
        start_step=start_step,
        sample_stride=sample_stride,
        pair_weight=pair_weight,
    )
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    arm.project_parameters()
    return arm, loss.item(), terms["pair"].item()


control, control_loss, control_pair = run_probe_update(0.0)
duplicate, duplicate_loss, _ = run_probe_update(0.0)
assert control_loss == duplicate_loss
torch.testing.assert_close(control.state_dict(), duplicate.state_dict(), rtol=0, atol=0)
assert any(
    not torch.equal(parameter, initial_state[name])
    for name, parameter in control.named_parameters()
)

active, active_loss, active_pair = run_probe_update(1.0)
assert active_pair == control_pair
assert abs(active_loss - control_loss - control_pair) < 1e-6
control_parameters = dict(control.named_parameters())
assert any(
    not torch.equal(parameter, control_parameters[name])
    for name, parameter in active.named_parameters()
)
print("Paired update check passed: zero-weight arms matched; the active arm differed.")

data = Path("results/cx-sugar-reliable-return-data-20261113")
ordinary_rows = json.loads((data / "trajectories.json").read_text())["train"]
short_rows = [row for row in ordinary_rows if row["protocol"][-1][0] <= 8.0]
families = make_probe_families("train", duration_s=4.0)
ordinary_scale_mm = config["length_scale_mm"]

update_batches = iter_matched_batches(
    circuit,
    short_rows,
    families,
    dt=dt,
    ordinary_scale_mm=ordinary_scale_mm,
    target_energy_mm2=config["normalization"]["target_energy_mm2"],
    updates=2,
    ordinary_batch_size=2,
    seed=0,
)

_, history = train_matched(
    circuit,
    initial_state,
    update_batches,
    dt=dt,
    ordinary_scale_mm=ordinary_scale_mm,
    probe_scale_mm=4.0,
    pair_weight=1.0,
    probe_fraction=0.5,
)

assert len(history) == 2
assert history[0]["control"]["pair_loss"] == history[0]["active"]["pair_loss"]
print("Matched training check passed: both arms completed two sampled updates.")
