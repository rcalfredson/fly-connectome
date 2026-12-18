"""Assemble verified direct PFN inputs to hDeltaG for replay and training."""

import json
from pathlib import Path
import shutil

import pandas as pd

from .data import Circuit, digest, verify_bundle, write_json
from .hdeltac import PAIR, contact_matrix
from .resume import scheduled_checkpoint_name
from .vdeltaf import EXTENSION_SIZES, HDELTA_CANDIDATES


PFN_TYPES = ("PFNd", "PFNv")
WARM_START_PARENTS = {
    "vDeltaG": (), "vDeltaD": ("vDeltaG",), "hDeltaF": ("vDeltaD",), "hDeltaJ": ("vDeltaD",),
    "vDeltaI_b": ("vDeltaD", *HDELTA_CANDIDATES),
}
TARGET = "hDeltaG"


def verify_census(census, snapshot):
    manifest = verify_bundle(census)
    if not {"targets.csv", "incoming_connections.csv"} <= manifest["artifacts"].keys():
        raise ValueError("Require verified census targets and incoming contacts.")
    if snapshot != manifest.get("snapshot"):
        raise ValueError("The census and prepared source must use the same MaleCNS snapshot.")
    return manifest


def add_projections(circuit, census):
    inputs = dict(zip(circuit.input_ids, circuit.input_types, strict=True))
    target_ids = [body for body, kind in zip(circuit.dynamic_ids, circuit.dynamic_types, strict=True)
                  if kind == TARGET]
    if not target_ids:
        raise ValueError("The circuit must include hDeltaG.")
    targets = pd.read_csv(census / "targets.csv")
    audited = targets.loc[targets.type.eq(TARGET), "bodyId"]
    if audited.duplicated().any() or set(audited) != set(target_ids):
        raise ValueError("Census hDeltaG IDs differ from the circuit.")
    census_rows = pd.read_csv(census / "incoming_connections.csv")
    rows = census_rows.loc[census_rows.bodyId_post.isin(target_ids)
                          & census_rows.bodyId_pre.isin(inputs)]
    if not rows.type.eq(rows.bodyId_pre.map(inputs)).all():
        raise ValueError("Census PFN types differ from the circuit.")
    pre_index = {body: i for i, body in enumerate(circuit.input_ids)}
    post_index = {body: i for i, body in enumerate(circuit.dynamic_ids)}
    edges = []
    for source in PFN_TYPES:
        selected = rows.loc[rows.type.eq(source), [*PAIR, "weight"]].sort_values(PAIR)
        source_ids = [body for body, kind in inputs.items() if kind == source]
        matrix = contact_matrix(selected, source_ids, target_ids)
        denominator = float(matrix.to_numpy().sum() / len(target_ids))
        if denominator <= 0:
            raise ValueError(f"No direct {source} contacts to hDeltaG in the verified census.")
        edges.extend(dict(pre=pre_index[edge.bodyId_pre], post=post_index[edge.bodyId_post],
                          contacts=int(edge.weight), denominator=denominator,
                          source_type=source, target_type=TARGET)
                     for edge in selected.itertuples(index=False))
    return Circuit(**dict(circuit.as_dict(), edges=[*circuit.edges, *edges])), edges


def prepare(source, census, output):
    """Create a prepared bundle with byte-identical tasks and appended PFN edges."""
    from .__main__ import begin, fail, finish

    source, census, output = (Path(path).resolve() for path in (source, census, output))
    for archive in (source, census):
        if output.is_relative_to(archive) or archive.is_relative_to(output):
            raise ValueError("Output must be separate from the prepared source and census.")
    source_sha = digest(source / "manifest.json")
    census_sha = digest(census / "manifest.json")
    manifest = verify_bundle(source)
    if manifest["kind"] != "home_vector_prepared_v1":
        raise ValueError("Require a prepared home-vector bundle.")
    circuit = Circuit(**json.loads((source / "circuit.json").read_text()))
    provenance = json.loads((source / "sources.json").read_text())
    census_manifest = verify_census(census, provenance["snapshot"])
    expanded, edges = add_projections(circuit, census)
    variant = manifest["settings"].get("circuit_variant", "core") + "_pfn_hdeltag"
    output, record = begin(
        output, "home_vector_prepared_v1", **dict(
            manifest["settings"], source=str(source), source_manifest_sha256=source_sha,
            census=str(census), census_manifest_sha256=census_sha, circuit_variant=variant,
        ),
    )
    try:
        for name in manifest["artifacts"]:
            if name not in {"circuit.json", "sources.json"}:
                shutil.copyfile(source / name, output / name)
        write_json(output / "circuit.json", expanded.as_dict())
        provenance["circuit_variant"] = variant
        provenance["omitted"] = [item for item in provenance["omitted"]
                                 if item != "PFNd/PFNv -> hDeltaG (unqueried)"]
        provenance["source_sha256"].update({
            str(census / name): census_manifest["artifacts"][name]
            for name in ("targets.csv", "incoming_connections.csv")
        })
        provenance["source_sha256"][str(census / "manifest.json")] = census_sha
        for source_type in PFN_TYPES:
            block = [edge for edge in edges if edge["source_type"] == source_type]
            provenance["projections"].append(dict(
                source_type=source_type, target_type=TARGET,
                contacts=sum(edge["contacts"] for edge in block), positive_pairs=len(block),
                denominator=block[0]["denominator"], source_file=str(census / "incoming_connections.csv"),
            ))
        write_json(output / "sources.json", provenance)
        verify_bundle(census)
        if digest(census / "manifest.json") != census_sha:
            raise ValueError("The census changed during preparation.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise
    return dict(output=str(output), added_edges=len(edges), edges=len(expanded.edges))


def initialize_from_selected(network, circuit, prepared, training, dt, checkpoint_update=None):
    """Warm-start an unchanged circuit or an approved append-only extension."""
    import torch

    training = Path(training).resolve()
    if checkpoint_update is not None and (type(checkpoint_update) is not int or checkpoint_update < 1):
        raise ValueError("Initialization checkpoint update must be a positive integer.")
    name = "best.pt" if checkpoint_update is None else scheduled_checkpoint_name(checkpoint_update)
    manifest_sha = digest(training / "manifest.json")
    manifest = verify_bundle(training)
    if (manifest["kind"] != "home_vector_training_v1" or manifest["settings"]["benchmark"]
            or not manifest["settings"]["recurrence"] or name not in manifest["artifacts"]):
        raise ValueError(f"Require verified recurrent home-vector checkpoint {name}.")
    parent = Path(manifest["settings"]["source"])
    old_task = verify_bundle(parent)
    new_task = verify_bundle(prepared)
    if digest(parent / "manifest.json") != manifest["settings"]["source_manifest_sha256"]:
        raise ValueError("The original prepared bundle differs from the training source.")
    if any(old_task["artifacts"][name] != new_task["artifacts"][name]
           for name in ("task.json", "trajectories.json")):
        raise ValueError("The selected checkpoint and prepared arm must use identical task data.")
    base = json.loads((training / "circuit.json").read_text())
    base_circuit = Circuit(**base)
    shared = len(base["edges"])
    old_size = len(base_circuit.dynamic_ids)
    old_populations = len(base_circuit.population_types)
    prefix = dict(circuit.as_dict(), edges=circuit.edges[:shared],
                  dynamic_ids=circuit.dynamic_ids[:old_size], dynamic_types=circuit.dynamic_types[:old_size])
    if prefix != base:
        raise ValueError("The prepared arm must preserve all original neurons, inputs, and edges.")
    new_types = circuit.dynamic_types[old_size:]
    if new_types:
        populations = tuple(dict.fromkeys(new_types))
        if ((len(populations) > 1 and populations != HDELTA_CANDIDATES)
                or any(kind not in WARM_START_PARENTS or kind in base_circuit.population_types
                       or not set(WARM_START_PARENTS[kind]).issubset(base_circuit.population_types)
                       for kind in populations)
                or circuit.population_types != (*base_circuit.population_types, *populations)
                or new_types != [kind for kind in populations for _ in range(EXTENSION_SIZES[kind])]):
            raise ValueError("Require a full approved population extension of the matching parent circuit.")
    new_edges = circuit.edges[shared:]
    input_count = len(circuit.input_ids)
    zeroed = []
    for index, edge in enumerate(new_edges, shared):
        if edge["post"] >= old_size:
            continue
        from_added_population = edge["pre"] >= input_count + old_size
        direct_pfn = (edge["pre"] < input_count and circuit.input_types[edge["pre"]] in PFN_TYPES
                      and circuit.dynamic_types[edge["post"]] == TARGET)
        if not (from_added_population or direct_pfn):
            raise ValueError("Added connections must touch the new population or be direct PFN input to hDeltaG.")
        zeroed.append(index)
    config = json.loads((training / "training_config.json").read_text())
    if config["dt_s"] != dt:
        raise ValueError("The checkpoint timestep must match the prepared task.")
    path = training / name
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    if checkpoint_update is not None and checkpoint["update"] != checkpoint_update:
        raise ValueError("Initialization checkpoint update differs from the requested update.")
    state = checkpoint["model"]
    with torch.no_grad():
        network.a[:shared].copy_(state["a"])
        network.a[zeroed] = 0.
        network.bias[:old_populations].copy_(state["bias"])
        network.tau[:old_populations].copy_(state["tau"])
        network.D[:, :old_size].copy_(state["D"])
        network.D[:, old_size:].zero_()
        network.d.copy_(state["d"])
    if digest(training / "manifest.json") != manifest_sha:
        raise ValueError("The initialization source changed while loading.")
    added = (dict(added_neurons=len(new_types), zero_initialized_added_edges=len(zeroed)) if new_types
             else dict(added_edge_initial_coefficient=0.))
    return dict(initialization_source=str(training), initialization_manifest_sha256=manifest_sha,
                initialization_checkpoint=dict(update=checkpoint["update"], checkpoint_sha256=digest(path)),
                added_edges=len(new_edges), **added)


