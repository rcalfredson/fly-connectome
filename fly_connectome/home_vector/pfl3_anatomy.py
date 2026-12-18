"""Audit MaleCNS PFL3 inputs, output laterality, and FC2 routes from the home-vector circuit."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from .__main__ import begin, finish, load
from .data import digest, verify_bundle, write_json
from ..circuit_extension import neuron_query, output_query, save_raw
from ..connectivity import DATASET, SERVER
from ..inputs import PAIR, UNTYPED, integers, upstream_query
from ..pfn import match_metadata


GOAL_TYPES = ("FC2A", "FC2B", "FC2C")
HEADING_TYPES = ("EPG", "EPGt", "Delta7")
TYPES = ("PFL3", *GOAL_TYPES, *HEADING_TYPES)


def validate_pairs(edges, field, ids):
    for column in (*PAIR, "weight"):
        edges[column] = integers(edges[column], column, 1)
    if edges.duplicated(PAIR).any() or not edges[field].isin(ids).all():
        raise ValueError("Duplicate contact pair or endpoint outside the surveyed population.")


def summarize(circuit, neurons, incoming, outgoing, output):
    neurons = neurons.copy()
    neurons["bodyId"] = integers(neurons.bodyId, "bodyId", 1)
    if neurons.bodyId.duplicated().any() or set(neurons.type) != set(TYPES):
        raise ValueError("Require distinct bodies from all surveyed types.")
    pfl3 = neurons.loc[neurons.type.eq("PFL3")].copy()
    goal = neurons.loc[neurons.type.isin(GOAL_TYPES)].copy()
    validate_pairs(incoming, "bodyId_post", pd.concat([pfl3, goal]).bodyId)
    validate_pairs(outgoing, "bodyId_pre", pfl3.bodyId)
    targets = pd.concat([pfl3, goal]).set_index("bodyId")
    received = incoming.groupby("bodyId_post").weight.sum().reindex(targets.index, fill_value=0)
    if not received.eq(targets.post).all():
        raise ValueError("Incoming contact totals differ from the annotated postsynaptic counts.")
    # These are annotated input locations, not functional angles or output sides.
    columns = pfl3.instance.str.extract(r"_([LR])(\d+)_C(\d+)(?:_|$)")
    columns.columns = ["pb_side", "pb_glomerulus", "fb_column"]
    if columns.isna().any().any():
        raise ValueError("Unexpected PFL3 column annotation.")
    pfl3 = pfl3.join(columns)
    fb = goal.instance.str.extract(r"_C(\d+)_([LR])(?:_|$)")
    fb.columns = ["fb_column", "annotation_side"]
    goal = goal.join(fb)
    if fb.isna().any().any():
        raise ValueError("Unexpected FC2 column annotation.")
    # LAL ROIs are distinct sides; do not aggregate nested region counts.
    for side in ("L", "R"):
        roi = f"LAL({side})"
        counts = outgoing.roiInfo.map(lambda value: json.loads(value).get(roi, {}).get("post", 0))
        pfl3[f"output_contacts_{side}"] = pfl3.bodyId.map(counts.groupby(outgoing.bodyId_pre).sum()).fillna(0).astype(int)
    left, right = pfl3.output_contacts_L, pfl3.output_contacts_R
    pfl3["lal_output_side"] = ["L" if l > 0 and r == 0 else "R" if r > 0 and l == 0 else "unresolved"
                                for l, r in zip(left, right, strict=True)]
    pfl3.to_csv(output / "pfl3_columns.csv", index=False)
    goal.to_csv(output / "fc2_columns.csv", index=False)

    incoming = incoming.copy()
    incoming["source_type"] = incoming.type.fillna(UNTYPED)
    incoming["target_type"] = incoming.bodyId_post.map(neurons.set_index("bodyId").type)
    base_types = dict(zip(circuit.input_ids + circuit.dynamic_ids,
                          circuit.input_types + circuit.dynamic_types, strict=True))
    incoming["in_home_vector_circuit"] = incoming.bodyId_pre.isin(base_types)
    projections = incoming.groupby(["source_type", "target_type", "in_home_vector_circuit"], as_index=False).agg(
        contacts=("weight", "sum"), positive_pairs=("weight", "size"),
        source_cells=("bodyId_pre", "nunique"), target_cells=("bodyId_post", "nunique"))
    projections.sort_values(["target_type", "contacts"], ascending=[True, False]).to_csv(output / "input_projections.csv", index=False)
    pfl3_inputs = incoming.loc[incoming.target_type.eq("PFL3")]
    per_cell = pfl3_inputs.pivot_table(index="bodyId_post", columns="source_type", values="weight", aggfunc="sum", fill_value=0)
    per_cell.to_csv(output / "pfl3_input_counts.csv")
    regional = pfl3_inputs.copy()
    for roi in ("PB", "FB"):
        regional[roi] = regional.roiInfo.map(lambda value: json.loads(value).get(roi, {}).get("post", 0))
    regional.groupby("source_type")[["weight", "PB", "FB"]].sum().to_csv(output / "pfl3_input_regions.csv")

    # Keep the column-level comparison separate from an inferred angular map.
    heading = neurons.loc[neurons.type.isin(("EPG", "EPGt"))].copy()
    pb = heading.instance.str.extract(r"_([LR])(\d+)(?:_|$)")
    pb.columns = ["source_pb_side", "source_pb_glomerulus"]
    heading = heading.join(pb)
    heading.to_csv(output / "epg_columns.csv", index=False)
    for name, members, source_columns, target_columns in (
        ("epg", heading, ["source_pb_side", "source_pb_glomerulus"], ["pb_side", "pb_glomerulus"]),
        ("fc2", goal.rename(columns={"fb_column": "source_fb_column"}), ["source_fb_column"], ["fb_column"]),
    ):
        selected = pfl3_inputs.merge(members[["bodyId", *source_columns]], left_on="bodyId_pre", right_on="bodyId")
        selected = selected.merge(pfl3[["bodyId", "lal_output_side", *target_columns]],
                                  left_on="bodyId_post", right_on="bodyId")
        selected.groupby(["source_type", *source_columns, "bodyId_post", "lal_output_side", *target_columns],
                         dropna=False, as_index=False).weight.sum().to_csv(output / f"{name}_column_contacts.csv", index=False)
    goal_inputs = incoming.loc[incoming.target_type.isin(GOAL_TYPES) & incoming.in_home_vector_circuit]
    routes = goal_inputs.merge(pfl3_inputs.loc[pfl3_inputs.source_type.isin(GOAL_TYPES)],
                               left_on="bodyId_post", right_on="bodyId_pre", suffixes=("_first", "_second"))
    routes = routes.rename(columns={"bodyId_pre_first": "source_body", "bodyId_post_first": "fc2_body",
                                    "bodyId_post_second": "pfl3_body", "weight_first": "contacts_into_fc2",
                                    "weight_second": "contacts_into_pfl3"})
    routes[["source_type_first", "source_body", "target_type_first", "fc2_body", "pfl3_body",
            "contacts_into_fc2", "contacts_into_pfl3"]].to_csv(output / "fc2_routes.csv", index=False)
    routes.groupby(["source_type_first", "target_type_first"], as_index=False).agg(
        cell_paths=("fc2_body", "size"), relay_cells=("fc2_body", "nunique"),
        pfl3_cells=("pfl3_body", "nunique")).to_csv(output / "fc2_route_summary.csv", index=False)
    for kind, members in (("heading", neurons.loc[neurons.type.isin(HEADING_TYPES)]), ("goal", goal)):
        selected = pfl3_inputs.loc[pfl3_inputs.bodyId_pre.isin(members.bodyId)]
        matrix = selected.pivot_table(index="bodyId_pre", columns="bodyId_post", values="weight", aggfunc="sum", fill_value=0)
        matrix.reindex(index=members.bodyId, columns=pfl3.bodyId, fill_value=0).to_csv(output / f"{kind}_to_pfl3_matrix.csv")


def run(source, output, contacts_from=None):
    source = Path(source).resolve()
    source_sha = digest(source / "manifest.json")
    circuit, _, _ = load(source)
    snapshot = json.loads((source / "sources.json").read_text())["snapshot"]
    output, record = begin(output, "home_vector_pfl3_anatomy_v1", source=str(source),
                           source_manifest_sha256=source_sha, types=TYPES)
    record["snapshot"] = snapshot
    try:
        if contacts_from is not None:
            archive = Path(contacts_from).resolve()
            archive_sha = digest(archive / "manifest.json")
            manifest = verify_bundle(archive)
            raw_names = ("neurons.csv", "incoming.csv", "outgoing.csv")
            if (manifest["kind"] != record["kind"] or manifest["snapshot"] != snapshot
                    or manifest["settings"]["source_manifest_sha256"] != source_sha
                    or not set(raw_names) <= manifest["artifacts"].keys()):
                raise ValueError("Require a matching archived survey.")
            record["settings"]["contacts_from"] = str(archive)
            record["settings"]["contacts_from_sha256"] = archive_sha
            for name in raw_names:
                (output / name).write_bytes((archive / name).read_bytes())
                if digest(output / name) != manifest["artifacts"][name]:
                    raise ValueError(f"Archived contact data changed during copying: {name}")
            if digest(archive / "manifest.json") != archive_sha:
                raise ValueError("The archived survey manifest changed during copying.")
        else:
            from dotenv import load_dotenv
            from neuprint import Client, fetch_meta

            if snapshot[:2] != [SERVER, DATASET]:
                raise ValueError("Require the configured MaleCNS dataset.")
            load_dotenv(Path.cwd() / ".env", override=False)
            token = os.environ.get("NEUPRINT_TOKEN", "").strip()
            if not token:
                raise ValueError("Set NEUPRINT_TOKEN before live extraction.")
            client = Client(SERVER, dataset=DATASET, token=token)
            meta = fetch_meta(client=client)
            if [meta.get("uuid"), meta.get("latestMutationId")] != snapshot[2:]:
                raise ValueError("Live snapshot differs from the prepared circuit.")
            query = neuron_query(TYPES)
            neurons = client.fetch_custom(query)
            record["queries"] = {"neurons": query}
            save_raw(output / "neurons.csv", neurons)
            ids = neurons.loc[neurons.type.isin(("PFL3", *GOAL_TYPES)), "bodyId"]
            query = upstream_query(ids)
            record["queries"]["incoming"] = query
            save_raw(output / "incoming.csv", client.fetch_custom(query))
            query = output_query(neurons.loc[neurons.type.eq("PFL3"), "bodyId"])
            record["queries"]["outgoing"] = query
            save_raw(output / "outgoing.csv", client.fetch_custom(query))
            match_metadata(fetch_meta(client=client), meta)
        tables = [pd.read_csv(output / f"{name}.csv") for name in ("neurons", "incoming", "outgoing")]
        summarize(circuit, *tables, output)
        finish(output, record)
    except Exception as error:
        # Avoid storing connection exceptions that might contain authentication details.
        record.update(status="failed", error_type=type(error).__name__)
        write_json(output / "manifest.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contacts-from", type=Path)
    args = parser.parse_args()
    run(args.source, args.output, args.contacts_from)


if __name__ == "__main__":
    main()
