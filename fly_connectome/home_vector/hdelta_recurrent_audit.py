"""Survey selected recurrent populations around the prepared home-vector circuit."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import pandas as pd

from .__main__ import begin, finish, load
from .data import digest, verify_bundle, write_json
from .hdeltac import contact_matrix
from .vdeltaf import (
    BASE_TYPES, CONTACT_COLUMNS, HDELTA_CANDIDATES, population_ids, projection_rows, validate_contacts,
)


CANDIDATES = HDELTA_CANDIDATES
ROUTES = (("hDeltaC", "vDeltaE"), ("vDeltaE", "hDeltaC"))


def connection_query(sources, targets, candidates):
    return f"""MATCH (s:Neuron)-[e:ConnectsTo]->(t:Neuron)
WHERE s.bodyId IN {sorted(sources)} AND t.bodyId IN {sorted(targets)}
  AND (s.bodyId IN {sorted(candidates)} OR t.bodyId IN {sorted(candidates)})
  AND e.weight >= 1
RETURN s.bodyId AS bodyId_pre, t.bodyId AS bodyId_post, e.weight AS weight
ORDER BY bodyId_pre, bodyId_post"""


def candidate_ids(circuit, neurons, candidates=CANDIDATES):
    ids = pd.to_numeric(neurons.bodyId, errors="raise")
    if (set(neurons.type) != set(candidates) or ids.isna().any() or (ids % 1 != 0).any()
            or (ids <= 0).any() or ids.duplicated().any()
            or set(ids) & set(circuit.input_ids + circuit.dynamic_ids)):
        raise ValueError(f"Require distinct exact-type {', '.join(candidates)} bodies outside the circuit.")
    return ids.astype("int64").tolist()


def load_candidate_anatomy(base, snapshot, anatomy, source_sha, populations):
    """Read selected candidate projections from a survey of the exact parent circuit."""
    if populations == ("vDeltaI_b",):
        surveyed = populations
        kind = "home_vector_vdeltai_b_recurrent_audit_v1"
        parents = ("vDeltaD", *HDELTA_CANDIDATES)
    else:
        surveyed = CANDIDATES
        kind = "home_vector_hdelta_recurrent_audit_v1"
        parents = ("vDeltaD",)
    manifest_sha = digest(anatomy / "manifest.json")
    manifest = verify_bundle(anatomy)
    required = {"candidate_neurons.csv", "candidate_contacts.csv"}
    if (not set(populations).issubset(surveyed) or not set(parents).issubset(base.population_types)
            or not source_sha or manifest["kind"] != kind
            or manifest["snapshot"] != list(snapshot)
            or manifest["settings"]["source_manifest_sha256"] != source_sha
            or not required <= manifest["artifacts"].keys()):
        raise ValueError("Require the matching recurrent survey of this prepared circuit and snapshot.")
    neurons = pd.read_csv(anatomy / "candidate_neurons.csv")
    candidate_ids(base, neurons, surveyed)
    selected = {kind: population_ids(base, neurons.loc[neurons.type.eq(kind)], kind) for kind in populations}
    ids = [body for members in selected.values() for body in members]
    edges = pd.read_csv(anatomy / "candidate_contacts.csv")
    incoming = edges.loc[edges.bodyId_post.isin(ids) & edges.bodyId_pre.isin(base.input_ids + base.dynamic_ids + ids)]
    outgoing = edges.loc[edges.bodyId_pre.isin(ids) & edges.bodyId_post.isin(base.dynamic_ids)]
    validate_contacts(base, ids, incoming, outgoing)
    projections = list(projection_rows(base, selected, incoming, outgoing))
    return selected, projections, manifest, manifest_sha


def summarize(circuit, neurons, edges, candidates=CANDIDATES, route_types=ROUTES):
    ids = candidate_ids(circuit, neurons, candidates)
    source_ids = circuit.input_ids + circuit.dynamic_ids
    contact_matrix(edges, source_ids + ids, circuit.dynamic_ids + ids)
    if not (edges.bodyId_pre.isin(ids) | edges.bodyId_post.isin(ids)).all():
        raise ValueError("Each surveyed pair must touch a candidate.")
    body_types = dict(zip(source_ids + ids, circuit.input_types + circuit.dynamic_types + neurons.type.tolist(),
                          strict=True))
    types = (*dict.fromkeys(circuit.input_types), *circuit.population_types, *candidates)
    base_pairs = {(source_ids[e["pre"]], circuit.dynamic_ids[e["post"]]) for e in circuit.edges}
    edges = edges.copy()
    pairs = set(zip(edges.bodyId_pre, edges.bodyId_post))
    edges["source_type"] = edges.bodyId_pre.map(body_types)
    edges["target_type"] = edges.bodyId_post.map(body_types)
    edges["reciprocal"] = [a != b and (b, a) in pairs for a, b in zip(edges.bodyId_pre, edges.bodyId_post)]
    projections = []
    for pre in types:
        for post in types:
            if post in circuit.input_types or not (pre in candidates or post in candidates):
                continue
            block = edges.loc[edges.source_type.eq(pre) & edges.target_type.eq(post)]
            projections.append(dict(source_type=pre, target_type=post, contacts=int(block.weight.sum()),
                                    positive_pairs=len(block), connected_sources=block.bodyId_pre.nunique(),
                                    connected_targets=block.bodyId_post.nunique(),
                                    reciprocal_directed_pairs=int(block.reciprocal.sum())))

    incoming, outgoing = defaultdict(set), defaultdict(set)
    for a, b in pairs:
        outgoing[a].add(b)
        incoming[b].add(a)
    route_rows = []
    for population in candidates:
        for pre_type, post_type in route_types:
            for relay in sorted(body for body in ids if body_types[body] == population):
                paths = [(pre, post) for pre in incoming[relay] if body_types[pre] == pre_type
                         for post in outgoing[relay] if body_types[post] == post_type]
                route_rows.extend(dict(source_type=pre_type, source_body=pre, relay_type=population,
                                       relay_body=relay, target_type=post_type, target_body=post,
                                       closes_via_base_edge=pre != post and (post, pre) in base_pairs)
                                  for pre, post in sorted(paths))
    routes = pd.DataFrame(route_rows, columns=[
        "source_type", "source_body", "relay_type", "relay_body", "target_type", "target_body",
        "closes_via_base_edge",
    ])
    totals = []
    for population in candidates:
        for pre, post in route_types:
            rows = routes.loc[routes.relay_type.eq(population) & routes.source_type.eq(pre) & routes.target_type.eq(post)]
            totals.append(dict(source_type=pre, relay_type=population, target_type=post,
                               relay_cells=rows.relay_body.nunique(), cell_paths=len(rows),
                               endpoint_pairs=len(rows.drop_duplicates(["source_body", "target_body"])),
                               closed_three_edge_cycles=int(rows.closes_via_base_edge.sum())))
    return edges, pd.DataFrame(projections), routes, pd.DataFrame(totals)


def reconcile(circuit, neurons, edges, census, candidates=CANDIDATES):
    surveyed = pd.read_csv(census / "targets.csv")
    expected = {body: kind for body, kind in zip(circuit.dynamic_ids, circuit.dynamic_types, strict=True)
                if kind in BASE_TYPES}
    if surveyed.bodyId.duplicated().any() or dict(zip(surveyed.bodyId, surveyed.type)) != expected:
        raise ValueError("The census must cover the original circuit's surveyed cells.")
    prior = pd.read_csv(census / "incoming_connections.csv")
    ids = candidate_ids(circuit, neurons, candidates)
    prior = prior.loc[prior.type.isin(candidates), CONTACT_COLUMNS]
    observed = edges.loc[edges.bodyId_pre.isin(ids) & edges.bodyId_post.isin(expected), CONTACT_COLUMNS]
    pd.testing.assert_frame_equal(contact_matrix(prior, ids, expected), contact_matrix(observed, ids, expected))


def fetch(circuit, snapshot, record, candidates=CANDIDATES):
    from dotenv import load_dotenv
    from neuprint import Client, fetch_meta
    from fly_connectome.circuit_extension import neuron_query
    from fly_connectome.connectivity import DATASET, SERVER
    from fly_connectome.pfn import match_metadata

    if snapshot[:2] != [SERVER, DATASET]:
        raise ValueError("The circuit must use the configured MaleCNS dataset.")
    load_dotenv(Path.cwd() / ".env", override=False)
    token = os.environ.get("NEUPRINT_TOKEN", "").strip()
    if not token:
        raise ValueError("Set NEUPRINT_TOKEN before live extraction.")
    client = Client(SERVER, dataset=DATASET, token=token)
    meta = fetch_meta(client=client)
    if [meta.get("uuid"), meta.get("latestMutationId")] != snapshot[2:]:
        raise ValueError("The live MaleCNS snapshot differs from the prepared circuit.")
    neurons_query = neuron_query(candidates)
    neurons = client.fetch_custom(neurons_query)
    ids = candidate_ids(circuit, neurons, candidates)
    query = connection_query(circuit.input_ids + circuit.dynamic_ids + ids, circuit.dynamic_ids + ids, ids)
    edges = client.fetch_custom(query)
    match_metadata(fetch_meta(client=client), meta)
    record.update(dataset_metadata=meta, queries={"neurons": neurons_query, "contacts": query})
    return neurons, edges


def run(source, census, output, contacts_from=None, candidates=CANDIDATES):
    source, census = source.resolve(), census.resolve()
    inputs = [source, census]
    if contacts_from is not None:
        contacts_from = contacts_from.resolve()
        inputs.append(contacts_from)
    hashes = {path: digest(path / "manifest.json") for path in inputs}
    circuit, _, _ = load(source)
    if candidates == CANDIDATES:
        kind, route_types = "home_vector_hdelta_recurrent_audit_v1", ROUTES
    else:
        if candidates != ("vDeltaI_b",):
            raise ValueError("Unsupported recurrent survey population.")
        kind = "home_vector_vdeltai_b_recurrent_audit_v1"
        route_types = tuple(
            (pre, post) for pre in (*dict.fromkeys(circuit.input_types), *circuit.population_types)
            for post in circuit.population_types if "hDeltaG" in (pre, post)
        )
    snapshot = json.loads((source / "sources.json").read_text())["snapshot"]
    if verify_bundle(census).get("snapshot") != snapshot:
        raise ValueError("The circuit and census must use the same MaleCNS snapshot.")
    output, record = begin(output, kind, source=str(source), source_manifest_sha256=hashes[source],
                           inputs={str(p): h for p, h in hashes.items()}, candidates=candidates, route_types=route_types)
    record["snapshot"] = snapshot
    try:
        if contacts_from is None:
            neurons, edges = fetch(circuit, snapshot, record, candidates)
            neurons = neurons.copy()
            neurons["labels"] = neurons.labels.map(json.dumps)
        else:
            archive = verify_bundle(contacts_from)
            required = {"candidate_neurons.csv", "candidate_contacts.csv"}
            if (archive["kind"] != record["kind"] or archive["snapshot"] != snapshot
                    or archive["settings"]["source_manifest_sha256"] != hashes[source]
                    or not required <= archive["artifacts"].keys()):
                raise ValueError("The archived contacts must use this prepared circuit and snapshot.")
            neurons = pd.read_csv(contacts_from / "candidate_neurons.csv")
            edges = pd.read_csv(contacts_from / "candidate_contacts.csv")
        reconcile(circuit, neurons, edges, census, candidates)
        pairs, projections, routes, totals = summarize(circuit, neurons, edges, candidates, route_types)
        for name, table in (
            ("candidate_neurons", neurons), ("candidate_contacts", edges), ("body_pairs", pairs),
            ("projection_counts", projections), ("cell_routes", routes), ("route_summary", totals),
        ):
            table.to_csv(output / f"{name}.csv", index=False)
        for path, sha in hashes.items():
            verify_bundle(path)
            if digest(path / "manifest.json") != sha:
                raise ValueError(f"Input bundle changed during the audit: {path}")
        finish(output, record)
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        write_json(output / "manifest.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "census", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--contacts-from", type=Path, help="Verified survey bundle for offline replay.")
    parser.add_argument("--candidate", choices=["vDeltaI_b"], help="Survey vDeltaI_b and its hDeltaG-centered routes.")
    args = parser.parse_args()
    candidates = (args.candidate,) if args.candidate else CANDIDATES
    run(args.source, args.census, args.output, args.contacts_from, candidates)


if __name__ == "__main__":
    main()
