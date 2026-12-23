"""Survey omitted hDelta inputs to FC2 and their routes through the current circuit."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .__main__ import begin, finish, load
from .data import digest, verify_bundle, write_json
from .pfl3_anatomy import GOAL_TYPES, HEADING_TYPES, validate_pairs
from ..circuit_extension import neuron_query, output_query, save_raw
from ..connectivity import DATASET, SERVER
from ..inputs import UNTYPED, upstream_query
from ..pfn import match_metadata

CANDIDATES = ("hDeltaL", "hDeltaH", "hDeltaE")
PAIR = ["bodyId_pre", "bodyId_post", "weight"]


def compare(left, right):
    pd.testing.assert_frame_equal(left[PAIR].sort_values(PAIR).reset_index(drop=True),
                                  right[PAIR].sort_values(PAIR).reset_index(drop=True))


def summarize(circuit, survey, fb5a, fc2, neurons, incoming, outgoing, output):
    archived = pd.read_csv(survey / "incoming.csv")
    surveyed = pd.read_csv(survey / "neurons.csv")
    fb5a_ids = pd.read_csv(fb5a / "neurons.csv").bodyId
    ids = set(neurons.bodyId)
    if (neurons.bodyId.duplicated().any() or set(neurons.type) != set(CANDIDATES)
            or ids & set(circuit.input_ids + circuit.dynamic_ids)
            or not neurons.consensusNt.eq("acetylcholine").all()):
        raise ValueError("Require distinct cholinergic candidate neurons outside the existing circuit.")
    if not set(archived.loc[archived.type.isin(CANDIDATES), "bodyId_pre"]) <= ids:
        raise ValueError("Candidate inventory is inconsistent with the archived FC2/PFL3 contacts.")
    validate_pairs(incoming, "bodyId_post", ids)
    validate_pairs(outgoing, "bodyId_pre", ids)
    candidates = neurons.set_index("bodyId")
    if not incoming.groupby("bodyId_post").weight.sum().reindex(candidates.index, fill_value=0).eq(candidates.post).all():
        raise ValueError("Candidate incoming totals differ from annotated postsynaptic counts.")

    # Independently queried overlaps must agree, including both FB5A directions.
    compare(outgoing.loc[outgoing.bodyId_post.isin(archived.bodyId_post)],
            archived.loc[archived.bodyId_pre.isin(ids)])
    pfl3_out = pd.read_csv(survey / "outgoing.csv")
    compare(incoming.loc[incoming.bodyId_pre.isin(pfl3_out.bodyId_pre)],
            pfl3_out.loc[pfl3_out.bodyId_post.isin(ids)])
    fb5a_in = pd.read_csv(fb5a / "incoming.csv")
    fb5a_out = pd.read_csv(fb5a / "outgoing.csv")
    compare(outgoing.loc[outgoing.bodyId_post.isin(fb5a_ids)], fb5a_in.loc[fb5a_in.bodyId_pre.isin(ids)])
    compare(incoming.loc[incoming.bodyId_pre.isin(fb5a_ids)], fb5a_out.loc[fb5a_out.bodyId_post.isin(ids)])
    compare(outgoing.loc[outgoing.bodyId_post.isin(ids)], incoming.loc[incoming.bodyId_pre.isin(ids)])

    groups = {"home_recurrent": circuit.dynamic_ids, "PFN": circuit.input_ids,
              "FC2": surveyed.loc[surveyed.type.isin(GOAL_TYPES), "bodyId"],
              "PFL3": surveyed.loc[surveyed.type.eq("PFL3"), "bodyId"],
              "compass": surveyed.loc[surveyed.type.isin(HEADING_TYPES), "bodyId"],
              "FB5A": fb5a_ids, "candidate": ids}
    classified, routes = {}, []
    for direction, frame, partner, candidate in (
        ("incoming", incoming, "bodyId_pre", "bodyId_post"),
        ("outgoing", outgoing, "bodyId_post", "bodyId_pre"),
    ):
        data = frame.copy()
        data["candidate_type"] = data[candidate].map(candidates.type)
        data["candidate_body"] = data[candidate]
        data["partner_body"] = data[partner]
        data["partner_type"] = data.type.fillna(UNTYPED)
        data["transmitter"] = data.consensusNt.fillna("unclear")
        data["partner_group"] = "other"
        for group, members in groups.items():
            data.loc[data[partner].isin(members), "partner_group"] = group
        for roi in ("FB", "FBl2", "FBl3", "FBl4", "FBl5", "FBl6", "FBl7", "FBl8"):
            data[roi] = data.roiInfo.map(lambda value: json.loads(value).get(roi, {}).get("post", 0))
        keys = ["candidate_type", "partner_group", "partner_type", "transmitter"]
        table = data.groupby(keys, as_index=False).agg(
            contacts=("weight", "sum"), pairs=("weight", "size"),
            partner_cells=("partner_body", "nunique"), candidate_cells=("candidate_body", "nunique"))
        total = data.groupby("candidate_type").weight.sum()
        table["fraction"] = table.contacts / table.candidate_type.map(total)
        table.sort_values(["candidate_type", "contacts"], ascending=[True, False]).to_csv(
            output / f"{direction}_populations.csv", index=False)
        data.groupby(["candidate_type", "candidate_body", "partner_group", "partner_type"], as_index=False).weight.sum().to_csv(
            output / f"{direction}_per_candidate.csv", index=False)
        data.groupby(keys, as_index=False)[["weight", "FB", "FBl2", "FBl3", "FBl4", "FBl5", "FBl6", "FBl7", "FBl8"]].sum().to_csv(
            output / f"{direction}_regions.csv", index=False)
        route = data.groupby(["candidate_type", "partner_group"], as_index=False).agg(
            contacts=("weight", "sum"), partner_cells=("partner_body", "nunique"),
            candidate_cells=("candidate_body", "nunique"))
        route["direction"] = direction
        route["fraction"] = route.contacts / route.candidate_type.map(total)
        routes.append(route)
        classified[direction] = data
        data.to_csv(output / f"{direction}_classified.csv", index=False)
    pd.concat(routes, ignore_index=True).to_csv(output / "circuit_routes.csv", index=False)

    first = classified["incoming"].loc[classified["incoming"].partner_group.ne("other")]
    second = classified["outgoing"].loc[classified["outgoing"].partner_group.isin(("FC2", "FB5A", "PFL3", "home_recurrent"))]
    paths = first[["candidate_type", "candidate_body", "partner_group", "partner_type", "partner_body", "weight"]].merge(
        second[["candidate_type", "candidate_body", "partner_group", "partner_type", "partner_body", "weight"]],
        on=["candidate_type", "candidate_body"], suffixes=("_in", "_out"))
    paths.to_csv(output / "two_hop_paths.csv", index=False)
    paths.groupby(["candidate_type", "partner_group_in", "partner_type_in", "partner_group_out", "partner_type_out"],
                  as_index=False).agg(relay_cells=("candidate_body", "nunique"), cell_paths=("candidate_body", "size"),
                                       source_cells=("partner_body_in", "nunique"), target_cells=("partner_body_out", "nunique")).to_csv(
        output / "two_hop_summary.csv", index=False)

    goal = classified["outgoing"].loc[classified["outgoing"].partner_group.eq("FC2")].copy()
    goal["target_column"] = goal.partner_body.map(fc2.fb_column)
    goal["target_angle_deg"] = goal.partner_body.map(fc2.spatial_preferred_deg)
    if goal.target_angle_deg.isna().any():
        raise ValueError("Missing FC2 target angle.")
    goal.groupby(["candidate_type", "candidate_body", "partner_type", "target_column"], as_index=False).weight.sum().to_csv(
        output / "fc2_column_contacts.csv", index=False)
    rows = []
    for (kind, body), cells in goal.groupby(["candidate_type", "candidate_body"]):
        phases = np.exp(1j * np.deg2rad(cells.target_angle_deg.to_numpy()))
        resultant = cells.weight.to_numpy() @ phases / cells.weight.sum()
        rows.append(dict(candidate_type=kind, bodyId=body, contacts=cells.weight.sum(),
                         fc2_cells=cells.partner_body.nunique(), angular_concentration=abs(resultant),
                         contact_weighted_angle_deg=np.rad2deg(np.angle(resultant))))
    pd.DataFrame(rows).to_csv(output / "fc2_output_profiles.csv", index=False)


def run(source, survey, fb5a, goal_input, output, contacts_from=None):
    source, survey, fb5a, goal_input = (Path(p).resolve() for p in (source, survey, fb5a, goal_input))
    paths = (source, survey, fb5a, goal_input)
    hashes = {str(p): digest(p / "manifest.json") for p in paths}
    circuit, _, _ = load(source)
    snapshot = json.loads((source / "sources.json").read_text())["snapshot"]
    sm, fm, gm = [verify_bundle(p) for p in paths[1:]]
    if (sm["kind"] != "home_vector_pfl3_anatomy_v1" or fm["kind"] != "home_vector_fb5a_audit_v1"
            or gm["kind"] != "home_vector_fc2_goal_input_v1"
            or sm["snapshot"] != snapshot or fm["snapshot"] != snapshot
            or sm["settings"]["source_manifest_sha256"] != hashes[str(source)]
            or fm["settings"]["survey_manifest_sha256"] != hashes[str(survey)]
            or fm["settings"]["goal_input_manifest_sha256"] != hashes[str(goal_input)]
            or gm["settings"]["inputs"].get(str(survey)) != hashes[str(survey)]):
        raise ValueError("Require matching verified circuit, FC2 and FB5A surveys.")
    fc2 = pd.read_csv(goal_input / "fc2_preferred_angles.csv").set_index("bodyId")
    output, record = begin(output, "home_vector_fc2_hdelta_audit_v1", inputs=hashes, candidates=CANDIDATES)
    record["snapshot"] = snapshot
    try:
        names = ("neurons", "incoming", "outgoing")
        if contacts_from is not None:
            archive = Path(contacts_from).resolve()
            manifest = verify_bundle(archive)
            if (manifest["kind"] != record["kind"] or manifest["snapshot"] != snapshot
                    or manifest["settings"]["inputs"] != hashes):
                raise ValueError("Require a matching archived candidate survey.")
            record["settings"].update(contacts_from=str(archive), contacts_from_sha256=digest(archive / "manifest.json"))
            for name in names:
                file = f"{name}.csv"
                (output / file).write_bytes((archive / file).read_bytes())
                if digest(output / file) != manifest["artifacts"][file]:
                    raise ValueError("Archived candidate contacts changed during copying.")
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
                raise ValueError("Live snapshot differs from the archived circuit.")
            query = neuron_query(CANDIDATES)
            neurons = client.fetch_custom(query)
            queries = dict(neurons=query, incoming=upstream_query(neurons.bodyId), outgoing=output_query(neurons.bodyId))
            record["queries"] = queries
            save_raw(output / "neurons.csv", neurons)
            for name in ("incoming", "outgoing"):
                save_raw(output / f"{name}.csv", client.fetch_custom(queries[name]))
            match_metadata(fetch_meta(client=client), meta)
        summarize(circuit, survey, fb5a, fc2, *(pd.read_csv(output / f"{name}.csv") for name in names), output)
        for path, sha in hashes.items():
            verify_bundle(path)
            if digest(Path(path) / "manifest.json") != sha:
                raise ValueError("An audit input changed during analysis.")
        if contacts_from is not None and digest(archive / "manifest.json") != record["settings"]["contacts_from_sha256"]:
            raise ValueError("Archived candidate manifest changed during analysis.")
        finish(output, record)
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        write_json(output / "manifest.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    for name in ("survey", "fb5a", "goal-input", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--contacts-from", type=Path)
    args = parser.parse_args()
    run(args.source, args.survey, args.fb5a, args.goal_input, args.output, args.contacts_from)


if __name__ == "__main__":
    main()
