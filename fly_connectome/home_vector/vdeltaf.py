"""Extract and attach vDeltaF to the prepared hDeltaC home-vector circuit."""

import argparse
import copy
import json
import os
from pathlib import Path

import pandas as pd

from .data import Circuit, TYPES, digest, verify_bundle, write_json
from .hdeltac import PAIR, contact_matrix


BASE_TYPES = (*TYPES, "hDeltaC")
POPULATION = "vDeltaF"
EXTENSION_SIZES = {
    "vDeltaF": 18, "vDeltaG": 18, "vDeltaD": 21, "hDeltaF": 8, "hDeltaJ": 31, "vDeltaI_b": 20,
}
HDELTA_CANDIDATES = ("hDeltaF", "hDeltaJ")
CONTACT_COLUMNS = [*PAIR, "weight"]


def check_base(base, population=POPULATION):
    if population == POPULATION:
        types, size, edges = BASE_TYPES, 65, 1626
    elif population == "vDeltaG":
        types, size, edges = (*BASE_TYPES, POPULATION), 83, 2086
    elif population == "vDeltaD":
        types, size, edges = (*BASE_TYPES, POPULATION, "vDeltaG"), 101, 2372
    else:
        raise ValueError(f"Unsupported population extension: {population}.")
    if (base.population_types, len(base.input_ids), len(base.dynamic_ids), len(base.edges)) != (types, 60, size, edges):
        raise ValueError(f"Require the reviewed 60-input, {size}-neuron base for {population}.")


def population_ids(base, neurons, population):
    ids = sorted(neurons.bodyId.tolist())
    size = EXTENSION_SIZES[population]
    if (len(ids) != size or len(set(ids)) != size or min(ids) <= 0
            or any(int(i) != i for i in ids) or not neurons.type.eq(population).all()
            or set(ids) & set(base.input_ids + base.dynamic_ids)):
        raise ValueError(f"Require the full population of {size} distinct {population} body IDs.")
    return [int(i) for i in ids]


def validate_contacts(base, ids, incoming, outgoing):
    contact_matrix(incoming, base.input_ids + base.dynamic_ids + ids, ids)
    contact_matrix(outgoing, ids, base.dynamic_ids)


def projection_rows(base, populations, incoming, outgoing):
    body_types = dict(zip(base.input_ids + base.dynamic_ids, base.input_types + base.dynamic_types, strict=True))
    body_types.update((body, population) for population, ids in populations.items() for body in ids)
    source_types = (*dict.fromkeys(base.input_types), *base.population_types, *populations)
    for edges, projections in (
        (incoming, [(source, target) for target in populations for source in source_types]),
        (outgoing, [(source, target) for source in populations for target in base.population_types]),
    ):
        sources = edges.bodyId_pre.map(body_types)
        targets = edges.bodyId_post.map(body_types)
        for source, target in projections:
            selected = edges[(sources == source) & (targets == target)]
            yield dict(source_type=source, target_type=target, contacts=int(selected.weight.sum()),
                       positive_pairs=len(selected)), selected


def load_anatomy(base, snapshot, anatomy, population):
    """Read a snapshot-matched population and verify its measured projections."""
    anatomy = Path(anatomy)
    check_base(base, population)
    manifest_sha = digest(anatomy / "manifest.json")
    manifest = verify_bundle(anatomy)
    if manifest["kind"] != f"home_vector_{population.lower()}_anatomy_v1" or manifest["snapshot"] != list(snapshot):
        raise ValueError(f"Require {population} anatomy from the base circuit's dataset snapshot.")
    required = {"base_circuit.json", "neurons.csv", "incoming_connections.csv", "outgoing_connections.csv"}
    if not required <= manifest["artifacts"].keys():
        raise ValueError("The anatomy manifest must cover the circuit, identities, and contacts.")
    if json.loads((anatomy / "base_circuit.json").read_text()) != base.as_dict():
        raise ValueError(f"{population} anatomy was extracted for a different base circuit.")
    ids = population_ids(base, pd.read_csv(anatomy / "neurons.csv"), population)
    incoming = pd.read_csv(anatomy / "incoming_connections.csv")
    outgoing = pd.read_csv(anatomy / "outgoing_connections.csv")
    validate_contacts(base, ids, incoming, outgoing)
    projections = list(projection_rows(base, {population: ids}, incoming, outgoing))
    if [row for row, _ in projections] != manifest["summary"]:
        raise ValueError("Projection summaries disagree with the saved contacts.")
    verify_bundle(anatomy)
    if digest(anatomy / "manifest.json") != manifest_sha:
        raise ValueError(f"{population} anatomy changed during reading.")
    return ids, projections, manifest, manifest_sha


def extend(base, provenance, anatomy, population=POPULATION, source_sha=None):
    """Verify the source bundle and append measured edges using the original normalization."""
    anatomy = Path(anatomy)
    requested = (population,) if isinstance(population, str) else tuple(population)
    from_recurrent_audit = requested in (("hDeltaF",), ("hDeltaJ",), HDELTA_CANDIDATES, ("vDeltaI_b",))
    if from_recurrent_audit:
        from .hdelta_recurrent_audit import load_candidate_anatomy

        populations, projections, manifest, manifest_sha = load_candidate_anatomy(
            base, provenance["snapshot"], anatomy, source_sha, requested,
        )
    else:
        if len(requested) != 1:
            raise ValueError("Only audited hDeltaF and hDeltaJ may be appended together.")
        population, = requested
        ids, projections, manifest, manifest_sha = load_anatomy(base, provenance["snapshot"], anatomy, population)
        populations = {population: ids}
    result = copy.deepcopy(base.as_dict())
    for population, ids in populations.items():
        result["dynamic_ids"].extend(ids)
        result["dynamic_types"].extend([population] * len(ids))
    pre = {body: i for i, body in enumerate(result["input_ids"] + result["dynamic_ids"])}
    post = {body: i for i, body in enumerate(result["dynamic_ids"])}
    provenance = copy.deepcopy(provenance)
    for row, edges in projections:
        target = row["target_type"]
        denominator = row["contacts"] / result["dynamic_types"].count(target)
        if from_recurrent_audit:
            source_file = "candidate_contacts.csv"
        else:
            source_file = "incoming_connections.csv" if target in populations else "outgoing_connections.csv"
        for edge in edges.itertuples(index=False):
            result["edges"].append(dict(pre=pre[edge.bodyId_pre], post=post[edge.bodyId_post],
                                        contacts=int(edge.weight), denominator=denominator,
                                        source_type=row["source_type"], target_type=target))
        provenance["projections"].append(dict(row, denominator=denominator,
                                                source_file=str((anatomy / source_file).resolve())))

    provenance["source_sha256"].update({
        str((anatomy / name).resolve()): value for name, value in manifest["artifacts"].items()
    })
    provenance["source_sha256"][str((anatomy / "manifest.json").resolve())] = manifest_sha
    variant = "_".join((provenance["circuit_variant"], *(kind.lower() for kind in populations)))
    provenance.update(circuit_variant=variant, added_types=[*provenance["added_types"], *populations])
    return Circuit(**result), provenance


def extract(client, source, outgoing_census, output, population=POPULATION):
    """Fetch bounded projections and reconcile outputs onto surveyed base neurons."""
    from neuprint import fetch_meta
    from fly_connectome.circuit_extension import neuron_query, save_raw
    from fly_connectome.connectivity import DATASET, SERVER
    from fly_connectome.pfn import match_metadata
    from .__main__ import begin, finish, load

    source, outgoing_census = Path(source).resolve(), Path(outgoing_census).resolve()
    base, _, _ = load(source)
    check_base(base, population)
    provenance = json.loads((source / "sources.json").read_text())
    snapshot = provenance["snapshot"]
    saved = verify_bundle(outgoing_census)
    if snapshot[:2] != [SERVER, DATASET] or saved.get("snapshot") != snapshot:
        raise ValueError("The prepared circuit and outgoing census must use the same MaleCNS snapshot.")
    targets = pd.read_csv(outgoing_census / "targets.csv")
    surveyed = {body: kind for body, kind in zip(base.dynamic_ids, base.dynamic_types, strict=True)
                if kind in BASE_TYPES}
    if targets.bodyId.duplicated().any() or dict(zip(targets.bodyId, targets.type)) != surveyed:
        raise ValueError("The outgoing census must cover the original 65 dynamic neurons.")
    output, record = begin(
        output, f"home_vector_{population.lower()}_anatomy_v1",
        source=str(source), source_manifest_sha256=digest(source / "manifest.json"),
        outgoing_census=str(outgoing_census),
        outgoing_census_manifest_sha256=digest(outgoing_census / "manifest.json"),
    )
    record.update(snapshot=snapshot, queries={}, weight="Standard all-ROI integer weight >=1.")
    try:
        meta = fetch_meta(client=client)
        if [meta.get("uuid"), meta.get("latestMutationId")] != snapshot[2:]:
            raise ValueError("The live dataset differs from the saved circuit snapshot.")
        query = neuron_query([population])
        record["queries"]["neurons"] = query
        neurons = client.fetch_custom(query)
        ids = population_ids(base, neurons, population)
        save_raw(output / "neurons.csv", neurons)
        write_json(output / "base_circuit.json", base.as_dict())
        results = []
        for name, sources, receivers in (
            ("incoming", base.input_ids + base.dynamic_ids + ids, ids),
            ("outgoing", ids, base.dynamic_ids),
        ):
            query = f"""MATCH (s:Neuron)-[e:ConnectsTo]->(t:Neuron)
WHERE s.bodyId IN {sorted(sources)} AND t.bodyId IN {sorted(receivers)} AND e.weight >= 1
RETURN s.bodyId AS bodyId_pre, t.bodyId AS bodyId_post, e.weight AS weight
ORDER BY bodyId_pre, bodyId_post"""
            record["queries"][name] = query
            edges = client.fetch_custom(query)
            contact_matrix(edges, sources, receivers)
            edges.to_csv(output / f"{name}_connections.csv", index=False)
            results.append(edges)
        incoming, outgoing = results
        prior = pd.read_csv(outgoing_census / "incoming_connections.csv")
        prior = prior.loc[prior.type.eq(population), CONTACT_COLUMNS]
        overlapping = outgoing.loc[outgoing.bodyId_post.isin(surveyed)]
        pd.testing.assert_frame_equal(contact_matrix(overlapping, ids, surveyed),
                                      contact_matrix(prior, ids, surveyed))
        record["summary"] = [row for row, _ in projection_rows(base, {population: ids}, incoming, outgoing)]
        record["dataset_metadata"] = meta
        match_metadata(fetch_meta(client=client), meta)
        verify_bundle(outgoing_census)
        if digest(outgoing_census / "manifest.json") != record["settings"]["outgoing_census_manifest_sha256"]:
            raise ValueError("The outgoing census changed during extraction.")
        finish(output, record)
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        write_json(output / "manifest.json", record)
        raise
    return record["summary"]


def initialize_from_original(network, circuit, training, dt):
    """Transfer the selected original checkpoint into either matched circuit."""
    import torch
    from .analysis.sugar_retrained_loops import load_selected_models

    training = Path(training).resolve()
    manifest_sha = digest(training / "manifest.json")
    models, base, _, config, selection = load_selected_models(training)
    check_base(base)
    n, e, p = len(base.dynamic_ids), len(base.edges), len(base.population_types)
    original = base.as_dict()
    expanded = circuit.as_dict()
    if circuit.population_types == (*BASE_TYPES, POPULATION):
        if (len(circuit.dynamic_ids) != n + 18 or circuit.dynamic_types[n:] != [POPULATION] * 18
                or any(edge["pre"] < len(base.input_ids) + n and edge["post"] < n
                       for edge in circuit.edges[e:])):
            raise ValueError("Require an appended vDeltaF population and edges touching it.")
        expanded = dict(expanded, dynamic_ids=expanded["dynamic_ids"][:n],
                        dynamic_types=expanded["dynamic_types"][:n], edges=expanded["edges"][:e])
    if expanded != original or dt != config["dt_s"]:
        raise ValueError("The shared circuit and timestep must match the original checkpoint.")

    prior = models["original"]
    with torch.no_grad():
        network.a[:e].copy_(prior.a)
        network.bias[:p].copy_(prior.bias)
        network.tau[:p].copy_(prior.tau)
        network.D[:, :n].copy_(prior.D)
        network.d.copy_(prior.d)
        # Start with zero vDeltaF influence on the original state and readout.
        outward_indices = [i for i, edge in enumerate(circuit.edges[e:], e) if edge["post"] < n]
        network.a[outward_indices] = 0.
    if digest(training / "manifest.json") != manifest_sha:
        raise ValueError("The initialization source changed while loading.")
    return dict(initialization_source=str(training), initialization_manifest_sha256=manifest_sha,
                initialization_checkpoint=selection["original"])


def main(population=POPULATION):
    parser = argparse.ArgumentParser(description=f"Extract and verify bounded {population} projections.")
    parser.add_argument("--source", type=Path, required=True, help=f"Prepared base circuit for {population}")
    parser.add_argument("--outgoing-census", type=Path, required=True, help="Verified 65-neuron input census")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from dotenv import load_dotenv
    from neuprint import Client
    from fly_connectome.connectivity import DATASET, SERVER

    load_dotenv(Path.cwd() / ".env", override=False)
    token = os.environ.get("NEUPRINT_TOKEN", "").strip()
    if not token:
        parser.error("Set NEUPRINT_TOKEN locally before extraction.")
    try:
        rows = extract(Client(SERVER, dataset=DATASET, token=token), args.source, args.outgoing_census,
                       args.output, population)
    except Exception as error:
        print(f"{population} extraction stopped ({type(error).__name__}).")
        return 1
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
