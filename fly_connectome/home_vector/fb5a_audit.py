"""Audit FB5A inputs, outputs and feedback routes using the MaleCNS snapshot."""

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


def summarize(circuit, survey, fc2, neurons, incoming, outgoing, output):
    archived = pd.read_csv(survey / "incoming.csv")
    surveyed = pd.read_csv(survey / "neurons.csv")
    expected = set(archived.loc[archived.type.eq("FB5A"), "bodyId_pre"])
    ids = set(neurons.bodyId)
    if ids != expected or neurons.bodyId.duplicated().any() or not neurons.type.eq("FB5A").all():
        raise ValueError("FB5A identities differ from the archived FC2/PFL3 survey.")
    validate_pairs(incoming, "bodyId_post", ids)
    validate_pairs(outgoing, "bodyId_pre", ids)
    targets = neurons.set_index("bodyId")
    if not incoming.groupby("bodyId_post").weight.sum().reindex(targets.index, fill_value=0).eq(targets.post).all():
        raise ValueError("FB5A incoming contacts differ from annotated postsynaptic counts.")

    # Cross-check independently queried edges wherever the archives overlap.
    pairs = ["bodyId_pre", "bodyId_post", "weight"]
    def compare(left, right):
        pd.testing.assert_frame_equal(left[pairs].sort_values(pairs).reset_index(drop=True),
                                      right[pairs].sort_values(pairs).reset_index(drop=True))

    compare(outgoing.loc[outgoing.bodyId_post.isin(archived.bodyId_post)],
            archived.loc[archived.bodyId_pre.isin(ids)])
    pfl3_out = pd.read_csv(survey / "outgoing.csv")
    compare(incoming.loc[incoming.bodyId_pre.isin(pfl3_out.bodyId_pre)],
            pfl3_out.loc[pfl3_out.bodyId_post.isin(ids)])
    compare(incoming.loc[incoming.bodyId_pre.isin(ids)], outgoing.loc[outgoing.bodyId_post.isin(ids)])

    groups = {"home_recurrent": circuit.dynamic_ids, "PFN": circuit.input_ids,
              "FC2": surveyed.loc[surveyed.type.isin(GOAL_TYPES), "bodyId"],
              "PFL3": surveyed.loc[surveyed.type.eq("PFL3"), "bodyId"],
              "compass": surveyed.loc[surveyed.type.isin(HEADING_TYPES), "bodyId"],
              "FB5A": ids}
    route_tables, fc2_profiles = [], []
    for direction, frame, partner, fb5a in (("incoming", incoming, "bodyId_pre", "bodyId_post"),
                                           ("outgoing", outgoing, "bodyId_post", "bodyId_pre")):
        data = frame.copy()
        data["partner_type"] = data.type.fillna(UNTYPED)
        data["transmitter"] = data.consensusNt.fillna("unclear")
        data["partner_group"] = "other"
        for group, members in groups.items():
            data.loc[data[partner].isin(members), "partner_group"] = group
        # ROI counts are reported separately as they may overlap anatomically.
        for roi in ("FB", "FBl4", "FBl5", "FBl6", "SMP", "SIP", "SLP", "CRE", "LAL", "PB"):
            data[roi] = data.roiInfo.map(lambda value: json.loads(value).get(roi, {}).get("post", 0))
        table = data.groupby(["partner_group", "partner_type", "transmitter"], as_index=False).agg(
            contacts=("weight", "sum"), pairs=("weight", "size"),
            partners=(partner, "nunique"), fb5a_cells=(fb5a, "nunique"))
        table["fraction"] = table.contacts / data.weight.sum()
        table.sort_values("contacts", ascending=False).to_csv(output / f"{direction}_populations.csv", index=False)
        data.groupby(["partner_group", "partner_type", fb5a], as_index=False).weight.sum().to_csv(
            output / f"{direction}_per_fb5a.csv", index=False)
        data.groupby(["partner_group", "partner_type"], as_index=False)[
            ["weight", "FB", "FBl4", "FBl5", "FBl6", "SMP", "SIP", "SLP", "CRE", "LAL", "PB"]].sum().to_csv(
            output / f"{direction}_regions.csv", index=False)
        data.to_csv(output / f"{direction}_classified.csv", index=False)
        route = data.groupby("partner_group", as_index=False).agg(
            contacts=("weight", "sum"), partners=(partner, "nunique"), fb5a_cells=(fb5a, "nunique"))
        route["direction"] = direction
        route["fraction"] = route.contacts / data.weight.sum()
        route_tables.append(route)
        # Use the same provisional spatial angles in both directions to
        # quantify the angular coverage of the FC2-FB5A feedback loop.
        goal = data.loc[data.partner_group.eq("FC2")].copy()
        goal["fc2_column"] = goal[partner].map(fc2.fb_column)
        goal["fc2_angle_deg"] = goal[partner].map(fc2.spatial_preferred_deg)
        if goal.fc2_angle_deg.isna().any():
            raise ValueError("Missing FC2 spatial angle.")
        goal.groupby([fb5a, "partner_type", "fc2_column"], as_index=False).weight.sum().to_csv(
            output / f"{direction}_fc2_columns.csv", index=False)
        for body, connections in goal.groupby(fb5a):
            contacts = connections.weight.sum()
            phases = np.exp(1j * np.deg2rad(connections.fc2_angle_deg.to_numpy()))
            fc2_profiles.append(dict(direction=direction, fb5a_body=body, contacts=contacts,
                                     fc2_cells=connections[partner].nunique(),
                                     angular_concentration=abs(connections.weight.to_numpy() @ phases / contacts)))
    pd.concat(route_tables, ignore_index=True).to_csv(output / "circuit_routes.csv", index=False)
    pd.DataFrame(fc2_profiles).to_csv(output / "fc2_feedback_profiles.csv", index=False)


def run(source, survey, goal_input, output, contacts_from=None):
    source, survey, goal_input = (Path(p).resolve() for p in (source, survey, goal_input))
    source_sha, survey_sha, goal_sha = (digest(p / "manifest.json") for p in (source, survey, goal_input))
    circuit, _, _ = load(source)
    snapshot = json.loads((source / "sources.json").read_text())["snapshot"]
    archived = verify_bundle(survey)
    if (archived["kind"] != "home_vector_pfl3_anatomy_v1" or archived["snapshot"] != snapshot
            or archived["settings"]["source_manifest_sha256"] != source_sha):
        raise ValueError("Require a matching archived PFL3/FC2 survey.")
    goal = verify_bundle(goal_input)
    if goal["kind"] != "home_vector_fc2_goal_input_v1" or goal["settings"]["inputs"].get(str(survey)) != survey_sha:
        raise ValueError("Require matching FC2 goal-angle mapping.")
    fc2 = pd.read_csv(goal_input / "fc2_preferred_angles.csv").set_index("bodyId")
    if fc2.index.duplicated().any() or not np.isfinite(fc2.spatial_preferred_deg).all():
        raise ValueError("Require distinct FC2 neurons with finite spatial angles.")
    output, record = begin(output, "home_vector_fb5a_audit_v1", source=str(source),
                           source_manifest_sha256=source_sha, survey=str(survey), survey_manifest_sha256=survey_sha,
                           goal_input=str(goal_input), goal_input_manifest_sha256=goal_sha)
    record["snapshot"] = snapshot
    try:
        names = ("neurons", "incoming", "outgoing")
        if contacts_from is not None:
            archive = Path(contacts_from).resolve()
            manifest = verify_bundle(archive)
            if (manifest["kind"] != record["kind"] or manifest["snapshot"] != snapshot
                    or manifest["settings"]["source_manifest_sha256"] != source_sha
                    or manifest["settings"]["survey_manifest_sha256"] != survey_sha):
                raise ValueError("Require a matching archived FB5A survey.")
            record["settings"].update(contacts_from=str(archive), contacts_from_sha256=digest(archive / "manifest.json"))
            for name in names:
                file = f"{name}.csv"
                (output / file).write_bytes((archive / file).read_bytes())
                if digest(output / file) != manifest["artifacts"][file]:
                    raise ValueError("Archived FB5A contacts changed during copying.")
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
            query = neuron_query(("FB5A",))
            neurons = client.fetch_custom(query)
            queries = dict(neurons=query, incoming=upstream_query(neurons.bodyId), outgoing=output_query(neurons.bodyId))
            record["queries"] = queries
            save_raw(output / "neurons.csv", neurons)
            for name in ("incoming", "outgoing"):
                save_raw(output / f"{name}.csv", client.fetch_custom(queries[name]))
            match_metadata(fetch_meta(client=client), meta)
        summarize(circuit, survey, fc2, *(pd.read_csv(output / f"{name}.csv") for name in names), output)
        for path, sha in ((survey, survey_sha), (goal_input, goal_sha)):
            verify_bundle(path)
            if digest(path / "manifest.json") != sha:
                raise ValueError("An input changed during analysis.")
        if contacts_from is not None and digest(archive / "manifest.json") != record["settings"]["contacts_from_sha256"]:
            raise ValueError("Archived FB5A manifest changed during analysis.")
        finish(output, record)
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        write_json(output / "manifest.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--goal-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contacts-from", type=Path)
    args = parser.parse_args()
    run(args.source, args.survey, args.goal_input, args.output, args.contacts_from)


if __name__ == "__main__":
    main()
