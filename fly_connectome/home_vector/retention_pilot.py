import argparse
import json
import math
from pathlib import Path

import torch

from fly_connectome.home_vector.analysis.sugar_retrained_loops import (
    load_selected_models,
)
from fly_connectome.home_vector.retention_training import (
    iter_matched_batches,
    make_probe_families,
    train_matched,
)


def main():
    parser = argparse.ArgumentParser(description="Run matched retention fine-tuning.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--pair-weight",
        type=float,
        default=1.0,
        help="Weight of the paired displacement loss in the active arm (default: 1.0)."
    )
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")

    if not math.isfinite(args.pair_weight) or args.pair_weight < 0:
        parser.error("--pair-weight must be finite and nonnegative")

    archive = Path("results/cx-sugar-reliable-return-training-seed0-20261113")
    data = Path("results/cx-sugar-reliable-return-data-20261113")
    models, circuit, _, config, selection = load_selected_models(archive)
    initial_state = models["original"].state_dict()
    ordinary_rows = json.loads((data / "trajectories.json").read_text())["train"]

    dt = config["dt_s"]
    ordinary_scale_mm = config["length_scale_mm"]
    target_energy_mm2 = config["normalization"]["target_energy_mm2"]
    probe_duration_s = 16.0
    probe_scale_mm = 4.0
    probe_fraction = 0.5
    pair_weight = args.pair_weight
    ordinary_batch_size = 2
    seed = 0

    families = make_probe_families("train", duration_s=probe_duration_s)
    update_batches = iter_matched_batches(
        circuit,
        ordinary_rows,
        families,
        dt=dt,
        ordinary_scale_mm=ordinary_scale_mm,
        target_energy_mm2=target_energy_mm2,
        updates=args.updates,
        ordinary_batch_size=ordinary_batch_size,
        seed=seed,
        device=args.device,
    )

    args.output.mkdir(parents=True, exist_ok=False)
    settings = {
        "archive": str(archive),
        "initial_checkpoint": selection["original"],
        "ordinary_data": str(data),
        "ordinary_split": "train",
        "probe_split": "train",
        "dt_s": dt,
        "ordinary_scale_mm": ordinary_scale_mm,
        "target_energy_mm2": target_energy_mm2,
        "probe_duration_s": probe_duration_s,
        "probe_scale_mm": probe_scale_mm,
        "probe_fraction": probe_fraction,
        "pair_weight": {"control": 0.0, "active": pair_weight},
        "ordinary_batch_size": ordinary_batch_size,
        "seed": seed,
        "updates": args.updates,
        "device": args.device,
    }
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    print(f"Starting {args.updates} paired updates on {args.device}", flush=True)
    networks, history = train_matched(
        circuit,
        initial_state,
        update_batches,
        dt=dt,
        ordinary_scale_mm=ordinary_scale_mm,
        probe_scale_mm=probe_scale_mm,
        pair_weight=pair_weight,
        probe_fraction=probe_fraction,
        device=args.device,
    )

    for name, network in networks.items():
        state = {
            key: value.detach().cpu() for key, value in network.state_dict().items()
        }
        torch.save(state, args.output / f"{name}_last.pt")
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Saved both final models and loss history to {args.output}")

if __name__ == "__main__":
    main()
