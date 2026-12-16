"""Compare vDeltaD/E/F/G within the prepared home-vector circuit boundary."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .__main__ import begin, fail, finish, load
from .data import digest, verify_bundle
from .vdeltaf import CONTACT_COLUMNS, load_anatomy


VDELTAS = ("vDeltaD", "vDeltaE", "vDeltaF", "vDeltaG")


def audit(source, anatomy, output):
    source_sha = digest(source / "manifest.json")
    circuit, _, _ = load(source)
    snapshot = json.loads((source / "sources.json").read_text())["snapshot"]
    ids, projections, _, anatomy_sha = load_anatomy(circuit, snapshot, anatomy, "vDeltaD")
    sources = circuit.input_ids + circuit.dynamic_ids
    body_types = dict(zip(sources + ids, circuit.input_types + circuit.dynamic_types + ["vDeltaD"] * len(ids),
                          strict=True))
    dynamic_types = (*circuit.population_types, "vDeltaD")
    input_types = list(dict.fromkeys(circuit.input_types))
    source_types = (*input_types, *dynamic_types)
    reference_edges = pd.DataFrame(
        [(sources[edge["pre"]], circuit.dynamic_ids[edge["post"]], edge["contacts"]) for edge in circuit.edges],
        columns=CONTACT_COLUMNS,
    )
    edges = pd.concat([reference_edges, *(frame[CONTACT_COLUMNS] for _, frame in projections if len(frame))],
                      ignore_index=True)
    edges["source_type"] = edges.bodyId_pre.map(body_types)
    edges["target_type"] = edges.bodyId_post.map(body_types)
    if edges.duplicated(CONTACT_COLUMNS[:2]).any():
        raise ValueError("Duplicated body pair in combined circuit audit.")
    pairs = set(zip(edges.bodyId_pre, edges.bodyId_post))
    edges["autapse"] = edges.bodyId_pre == edges.bodyId_post
    edges["reciprocal"] = [
        pre != post and (post, pre) in pairs for pre, post in zip(edges.bodyId_pre, edges.bodyId_post)
    ]

    by_type = edges.groupby(["source_type", "target_type"], sort=False)
    counts = by_type.agg(contacts=("weight", "sum"), positive_pairs=("weight", "size"),
                         autapses=("autapse", "sum"), reciprocal_pairs=("reciprocal", "sum"))
    index = pd.MultiIndex.from_product([source_types, dynamic_types], names=counts.index.names)
    counts = counts.reindex(index, fill_value=0)
    counts["share_of_target_input"] = counts.contacts / counts.contacts.groupby(level="target_type").transform("sum")
    counts["share_of_source_output"] = counts.contacts / counts.contacts.groupby(level="source_type").transform("sum")
    touching = counts.index.get_level_values("source_type").isin(VDELTAS) | counts.index.get_level_values(
        "target_type"
    ).isin(VDELTAS)
    population_rows = []
    for population in VDELTAS:
        incoming = counts.xs(population, level="target_type").contacts
        outgoing = counts.xs(population, level="source_type").contacts
        recurrent_inputs = incoming.loc[list(dynamic_types)]
        population_rows.append(dict(
            population=population, neurons=list(body_types.values()).count(population),
            input_contacts=int(incoming.sum()), pfn_input_contacts=int(incoming.loc[input_types].sum()),
            recurrent_input_contacts=int(recurrent_inputs.sum()),
            within_population_contacts=int(incoming[population]), output_contacts=int(outgoing.sum()),
        ))

    output, record = begin(output, "home_vector_vdelta_circuit_audit_v1",
                           source=str(source.resolve()), source_manifest_sha256=source_sha,
                           anatomy=str(anatomy.resolve()), anatomy_manifest_sha256=anatomy_sha)
    try:
        counts.loc[touching].to_csv(output / "projection_counts.csv")
        pd.DataFrame(population_rows).to_csv(output / "population_summary.csv", index=False)
        edges.loc[edges.source_type.isin(VDELTAS) | edges.target_type.isin(VDELTAS)].to_csv(
            output / "body_pairs.csv", index=False,
        )
        record.update(snapshot=snapshot, reference_edge_count=len(reference_edges),
                      audited_projection_count=int(touching.sum()), vdelta_d_edge_count=len(edges) - len(reference_edges))
        verify_bundle(anatomy)
        if digest(anatomy / "manifest.json") != anatomy_sha:
            raise ValueError("vDeltaD anatomy changed during the audit.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "anatomy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.anatomy, args.output)


if __name__ == "__main__":
    main()
