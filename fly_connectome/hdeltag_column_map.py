"""Audit hDeltaG output positions against layer-6 dendritic landmarks."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median


AXES = ("x", "y", "z")
COLUMNS = tuple(range(1, 9))
SITE_KINDS = {("pre", "axon"): "axon", ("post", "dendrite"): "dendrite"}


def audit(source, circuit_path, output):
    """Write site counts, centers, and every axon-to-landmark distance."""
    coordinates = source / "coordinates.json"
    bodies_path = source / "probe_bodies.csv"
    sites_path = source / "fb_sites_raw.csv"
    metadata = json.loads(coordinates.read_text())
    paths = (coordinates, bodies_path, sites_path, circuit_path)
    hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}
    for path in (bodies_path, sites_path):
        if hashes[str(path)] != metadata["artifact_sha256"][path.name]:
            raise ValueError(f"Source hash does not match coordinate manifest: {path}")

    with bodies_path.open(newline="") as stream:
        bodies = [row for row in csv.DictReader(stream) if row["type"] == "hDeltaG"]
    labels = {int(row["bodyId"]): int(row["annotation_column"]) for row in bodies}
    circuit = json.loads(circuit_path.read_text())
    model_ids = {
        body_id
        for body_id, cell_type in zip(circuit["dynamic_ids"], circuit["dynamic_types"], strict=True)
        if cell_type == "hDeltaG"
    }
    if len(bodies) != 8 or set(labels) != model_ids or sorted(labels.values()) != list(COLUMNS):
        raise ValueError("Require the eight modeled hDeltaG bodies with unique labels C1–C8.")

    scale = metadata["native_to_um_per_axis"]
    if len(scale) != len(AXES) or any(not math.isfinite(factor) or factor <= 0 for factor in scale):
        raise ValueError("Require three positive, finite coordinate scales in micrometers.")
    sites = defaultdict(list)
    with sites_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            body_id = int(row["bodyId"])
            kind = SITE_KINDS.get((row["synapse_type"], row["compartment"]))
            if body_id in labels and row["FBl6"] == "True" and kind is not None:
                point = tuple(float(row[axis]) * factor for axis, factor in zip(AXES, scale, strict=True))
                sites[body_id, kind].append(point)

    for body_id in labels:
        for kind in SITE_KINDS.values():
            if (body_id, kind) not in sites:
                raise ValueError(f"Body {body_id} has no qualifying layer-6 {kind} sites.")

    rows = []
    for statistic in (median, mean):
        centers = {
            key: tuple(statistic(axis_values) for axis_values in zip(*points))
            for key, points in sites.items()
        }
        for body_id, column in sorted(labels.items(), key=lambda item: item[1]):
            axon = centers[body_id, "axon"]
            dendrite = centers[body_id, "dendrite"]
            distances = {
                label: math.dist(axon, centers[other_id, "dendrite"])
                for other_id, label in labels.items()
            }
            nearest, second, *_ = sorted(distances, key=distances.__getitem__)
            rows.append({
                "statistic": statistic.__name__,
                "body_id": body_id,
                "annotation_column": column,
                "axon_site_count": len(sites[body_id, "axon"]),
                "dendrite_site_count": len(sites[body_id, "dendrite"]),
                **{f"axon_{axis}_um": value for axis, value in zip(AXES, axon)},
                **{f"dendrite_{axis}_um": value for axis, value in zip(AXES, dendrite)},
                "nearest_landmark_column": nearest,
                "second_nearest_landmark_column": second,
                **{f"distance_to_C{label}_um": distances[label] for label in COLUMNS},
            })

    output.mkdir(parents=True, exist_ok=False)
    with (output / "landmark_distances.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "input_sha256": hashes,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_to_um_per_axis": scale,
        "layer_flag": "FBl6",
        "axon_sites": {"synapse_type": "pre", "compartment": "axon"},
        "dendritic_landmark_sites": {"synapse_type": "post", "compartment": "dendrite"},
    }
    (output / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Saved full-population coordinate archive")
    parser.add_argument("--circuit", type=Path, required=True, help="Frozen model circuit.json")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    audit(args.source, args.circuit, args.output)


if __name__ == "__main__":
    main()
