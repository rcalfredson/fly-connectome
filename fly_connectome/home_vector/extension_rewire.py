"""Prepare a size-matched rewiring control for the combined hDelta expansion."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from .__main__ import begin, fail, finish
from .data import Circuit, digest, rewire, verify_bundle, write_json
from .vdeltaf import EXTENSION_SIZES, HDELTA_CANDIDATES


def check_parent(circuit, parent):
    edge_start = len(parent.edges)
    cell_start = len(parent.dynamic_ids)
    prefix = dict(circuit.as_dict(), edges=circuit.edges[:edge_start],
                  dynamic_ids=circuit.dynamic_ids[:cell_start], dynamic_types=circuit.dynamic_types[:cell_start])
    expected_types = [kind for kind in HDELTA_CANDIDATES for _ in range(EXTENSION_SIZES[kind])]
    if (prefix != parent.as_dict() or "vDeltaD" not in parent.population_types
            or circuit.dynamic_types[cell_start:] != expected_types
            or any(e["pre"] < len(parent.input_ids) + cell_start and e["post"] < cell_start
                   for e in circuit.edges[edge_start:])):
        raise ValueError("Require the audited combined hDeltaF/hDeltaJ expansion of the prepared vDeltaD parent.")
    return edge_start


def projection_totals(edges):
    sources, targets, weights = Counter(), Counter(), Counter()
    for edge in edges:
        block = edge["source_type"], edge["target_type"]
        sources[(*block, edge["pre"])] += 1
        targets[(*block, edge["post"])] += 1
        weights[(*block, edge["contacts"], edge["denominator"])] += 1
    return sources, targets, weights


def prepare(source, output, seed):
    source, output = Path(source).resolve(), Path(output).resolve()
    source_sha = digest(source / "manifest.json")
    manifest = verify_bundle(source)
    settings = manifest["settings"]
    if (manifest["kind"] != "home_vector_prepared_v1" or "extension_rewire" in settings
            or "source_manifest_sha256" not in settings):
        raise ValueError("Require the prepared anatomical expansion.")
    parent_path = Path(settings["source"]).resolve()
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in (source, parent_path)):
        raise ValueError("Output must be separate from the anatomical source and parent.")
    parent_sha = digest(parent_path / "manifest.json")
    parent_manifest = verify_bundle(parent_path)
    if (parent_sha != settings["source_manifest_sha256"]
            or any(manifest["artifacts"][name] != parent_manifest["artifacts"][name]
                   for name in ("task.json", "trajectories.json"))):
        raise ValueError("Require the exact anatomical parent and identical task data.")
    circuit = Circuit(**json.loads((source / "circuit.json").read_text()))
    parent = Circuit(**json.loads((parent_path / "circuit.json").read_text()))
    edge_start = check_parent(circuit, parent)
    # Preserve the parent prefix so the same selected checkpoint can warm-start each arm.
    rewired, blocks = rewire(circuit, seed, start_edge=edge_start)
    original, randomized = circuit.edges[edge_start:], rewired.edges[edge_start:]
    if (check_parent(rewired, parent) != edge_start
            or projection_totals(original) != projection_totals(randomized)):
        raise ValueError("Rewiring changed the preserved parent or projection totals.")
    original_pairs = {(e["pre"], e["post"]) for e in original}
    changed_pairs = sum((e["pre"], e["post"]) not in original_pairs for e in randomized)
    if not changed_pairs:
        raise ValueError("No appended body pairs changed.")
    provenance = json.loads((source / "sources.json").read_text())
    variant = f"{provenance['circuit_variant']}_rewire_{seed}"
    provenance["circuit_variant"] = variant
    provenance["extension_rewire"] = {
        "seed": seed, "anatomical_source": str(source), "anatomical_manifest_sha256": source_sha,
        "fixed_parent": str(parent_path), "parent_manifest_sha256": parent_sha, "first_rewired_edge": edge_start,
        "method": "Directed degree-preserving swaps and contact-count shuffle within each appended projection.",
    }
    output, record = begin(output, "home_vector_prepared_v1", **dict(
        settings, source=str(source), source_manifest_sha256=source_sha, circuit_variant=variant,
        extension_rewire=provenance["extension_rewire"],
    ))
    try:
        for name in manifest["artifacts"]:
            if name not in {"circuit.json", "sources.json"}:
                shutil.copyfile(source / name, output / name)
        write_json(output / "circuit.json", rewired.as_dict())
        write_json(output / "sources.json", provenance)
        write_json(output / "extension_rewire_diagnostics.json", dict(
            preserved_parent_edges=edge_start, appended_edges=len(randomized), changed_pairs=changed_pairs, blocks=blocks,
        ))
        verify_bundle(parent_path)
        if digest(parent_path / "manifest.json") != parent_sha:
            raise ValueError("The parent changed during preparation.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise
    return dict(output=str(output), preserved_parent_edges=edge_start, appended_edges=len(randomized),
                changed_pairs=changed_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Prepared anatomical hDeltaF/hDeltaJ bundle")
    parser.add_argument("--seed", type=int, required=True, help="Rewiring seed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
