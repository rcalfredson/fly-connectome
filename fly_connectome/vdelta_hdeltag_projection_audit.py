"""Compare vDeltaD/E/F/G contacts and source locations onto the hDeltaG columns."""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .connectivity import DATASET, SERVER
from .home_vector.__main__ import begin, finish
from .home_vector.data import digest, verify_bundle, write_json
from .pfn import match_metadata
from .vdeltae_contact_audit import PAIR, XYZ, directed_contact_query, standard_mask

TYPES = ("vDeltaD", "vDeltaE", "vDeltaF", "vDeltaG")
SIZES = dict(zip(TYPES, (21, 18, 18, 18), strict=True))
COLUMNS = list(range(1, 9))


def source_tables(census, column_map):
    record = verify_bundle(census)
    manifest = json.loads((column_map / "manifest.json").read_text())
    for path, sha in manifest["input_sha256"].items():
        if digest(path) != sha:
            raise ValueError(f"The hDeltaG column-map source changed: {path}.")
    geometry = pd.read_csv(column_map / "landmark_distances.csv")
    landmarks = geometry.loc[geometry.statistic.eq("median")].set_index("annotation_column").sort_index()
    if landmarks.index.tolist() != COLUMNS or not landmarks.body_id.is_unique:
        raise ValueError("Require eight distinct validated hDeltaG landmarks.")
    targets = pd.read_csv(census / "targets.csv")
    ids = set(targets.loc[targets.type.eq("hDeltaG"), "bodyId"])
    if ids != set(landmarks.body_id):
        raise ValueError("The hDeltaG columns and census targets differ.")
    all_edges = pd.read_csv(census / "incoming_connections.csv")
    sources = (all_edges.loc[all_edges.type.isin(TYPES), ["bodyId_pre", "type", "instance"]]
               .drop_duplicates().set_index("bodyId_pre"))
    if not sources.index.is_unique or sources.type.value_counts().to_dict() != SIZES:
        raise ValueError("Require complete distinct vDeltaD/E/F/G source populations.")
    tokens = sources.instance.str.extract(r"^vDelta[DEFG]_C([0-9])$", expand=False)
    if tokens.isna().any():
        raise ValueError("Unexpected source instance labels.")
    sources["instance_token"] = tokens.astype(int)
    edges = all_edges.loc[all_edges.bodyId_pre.isin(sources.index) & all_edges.bodyId_post.isin(ids)]
    return record, manifest, landmarks, sources, edges[[*PAIR, "weight"]]


def output_site_query(bodies):
    return f"""MATCH (n:Neuron)-[:Contains]->(:SynapseSet)-[:Contains]->(s:Synapse)
WHERE n.bodyId IN {sorted(map(int, bodies))}
  AND s.type = 'pre' AND s.compartment = 'axon' AND s.FBl6 = true
RETURN DISTINCT n.bodyId AS bodyId, id(s) AS site_id,
       s.location.x AS x, s.location.y AS y, s.location.z AS z
ORDER BY bodyId, site_id"""


def assign_output_centers(sites, landmarks, sources, scale):
    if not sites.bodyId.isin(sources.index).all() or sites.duplicated(["bodyId", "site_id"]).any():
        raise ValueError("Unexpected or duplicate source output sites.")
    if not np.isfinite(sites[XYZ].to_numpy(dtype=float)).all():
        raise ValueError("Source sites require finite coordinates.")
    centers = sites.groupby("bodyId")[XYZ].median().reindex(sources.index) * scale
    counts = sites.groupby("bodyId").size().reindex(sources.index, fill_value=0)
    reference = landmarks[[f"dendrite_{axis}_um" for axis in XYZ]].to_numpy()
    distance = np.linalg.norm(centers.to_numpy()[:, None, :] - reference[None, :, :], axis=-1)
    valid = counts.to_numpy() > 0
    order = np.argsort(distance, axis=1)
    nearest = order[:, 0]
    rows = sources.assign(layer6_axon_presynaptic_sites=counts,
                          nearest_hdeltag_dendritic_landmark=np.where(valid, np.array(COLUMNS)[nearest], np.nan),
                          nearest_distance_um=distance[np.arange(len(sources)), nearest],
                          runner_up_distance_um=distance[np.arange(len(sources)), order[:, 1]])
    for i, axis in enumerate(XYZ):
        rows[f"center_{axis}_um"] = centers.iloc[:, i]
    return rows


def compare_contacts(raw, edges, sources, landmarks, centers, threshold):
    if raw.contact_relationship_id.duplicated().any():
        raise ValueError("Duplicate synapse contact IDs.")
    if not raw.bodyId_pre.isin(sources.index).all() or not raw.bodyId_post.isin(landmarks.body_id).all():
        raise ValueError("Unexpected contact body IDs.")
    if not raw.synapse_type_pre.eq("pre").all() or not raw.synapse_type_post.eq("post").all():
        raise ValueError("Unexpected contact polarity.")
    accepted = raw.loc[standard_mask(raw, threshold)].copy()
    actual = accepted.groupby(PAIR).size().sort_index()
    expected = edges.set_index(PAIR).weight.sort_index()
    pd.testing.assert_series_equal(actual, expected, check_names=False, check_dtype=False)
    accepted["source_type"] = accepted.bodyId_pre.map(sources.type)
    accepted["source_instance_token"] = accepted.bodyId_pre.map(sources.instance_token)
    accepted["receiver_dendritic_column"] = accepted.bodyId_post.map(
        dict(zip(landmarks.body_id, landmarks.index, strict=True))
    )
    accepted["source_output_landmark"] = accepted.bodyId_pre.map(centers.nearest_hdeltag_dendritic_landmark)
    accepted["source_landmark_distance_um"] = accepted.bodyId_pre.map(centers.nearest_distance_um)
    return accepted


def plot(output, contacts):
    counts = contacts.groupby(["source_type", "receiver_dendritic_column"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=TYPES, columns=COLUMNS, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.2), layout="constrained")
    for kind in TYPES:
        fraction = counts.loc[kind] / counts.loc[kind].sum()
        axes[0].plot(COLUMNS, 100 * fraction, marker="o", label=kind)
    axes[0].set(xlabel="hDeltaG receiving body’s dendritic column", ylabel="Share of projection contacts (%)",
                xticks=COLUMNS)
    axes[0].legend(ncol=2)
    compartments = contacts.assign(compartment=contacts.compartment_post.fillna("unassigned"))
    parts = compartments.groupby(["source_type", "compartment"]).size().unstack(fill_value=0).reindex(TYPES)
    (100 * parts.div(parts.sum(axis=1), axis=0)).plot.bar(ax=axes[1], stacked=True, rot=0)
    axes[1].set(xlabel="Source population", ylabel="Share of projection contacts (%)")
    axes[1].legend(title="Receiving compartment")
    fig.savefig(output / "vdelta_inputs_to_hdeltag_comparison.png", dpi=175)
    plt.close(fig)


def run(client, census, column_map, output):
    from neuprint import fetch_meta

    record, geometry, landmarks, sources, edges = source_tables(census, column_map)
    if record["snapshot"][:2] != [SERVER, DATASET]:
        raise ValueError("The census must use the configured MaleCNS dataset.")
    scale = np.asarray(geometry["native_to_um_per_axis"])
    queries = {
        "contacts": directed_contact_query(sources.index, landmarks.body_id),
        "output_sites": output_site_query(sources.index),
    }
    output, manifest = begin(
        output, "vdelta_hdeltag_projection_audit_v1", census=str(census),
        census_manifest_sha256=digest(census / "manifest.json"), column_map=str(column_map),
        column_map_manifest_sha256=digest(column_map / "manifest.json"),
        column_landmarks_sha256=digest(column_map / "landmark_distances.csv"),
        queries=queries, snapshot=record["snapshot"], analysis_sha256=digest(__file__),
    )
    try:
        meta = fetch_meta(client=client)
        if [meta.get("uuid"), meta.get("latestMutationId")] != record["snapshot"][2:]:
            raise ValueError("The live dataset differs from the saved census snapshot.")
        if meta["voxelUnits"] != "nanometers" or not np.array_equal(np.asarray(meta["voxelSize"]) / 1000, scale):
            raise ValueError("The live coordinates differ from the landmark units.")
        raw = client.fetch_custom(queries["contacts"])
        raw.to_csv(output / "raw_contacts.csv", index=False)
        sites = client.fetch_custom(queries["output_sites"])
        sites.to_csv(output / "source_output_sites.csv", index=False)
        centers = assign_output_centers(sites, landmarks, sources, scale)
        centers.to_csv(output / "source_output_centers.csv", index_label="bodyId_pre")
        threshold = meta["postHighAccuracyThreshold"]
        accepted = compare_contacts(raw, edges, sources, landmarks, centers, threshold)
        accepted.to_csv(output / "contacts.csv", index=False)
        by_column = (accepted.groupby(["source_type", "receiver_dendritic_column"])
                     .size().rename("contacts"))
        by_column.to_csv(output / "receiver_columns.csv")
        (accepted.groupby(["source_type", "source_instance_token", "receiver_dendritic_column"])
         .size().rename("contacts").to_csv(output / "instance_tokens_by_receiver.csv"))
        (accepted.groupby(["source_type", "source_output_landmark", "receiver_dendritic_column"], dropna=False)
         .size().rename("contacts").to_csv(output / "source_landmarks_by_receiver.csv"))
        plot(output, accepted)
        match_metadata(fetch_meta(client=client), meta)
        verify_bundle(census)
        for path, name in ((census / "manifest.json", "census_manifest_sha256"),
                           (column_map / "manifest.json", "column_map_manifest_sha256"),
                           (column_map / "landmark_distances.csv", "column_landmarks_sha256")):
            if digest(path) != manifest["settings"][name]:
                raise ValueError(f"The audit input changed: {path}.")
        manifest["settings"]["standard_confidence_threshold"] = threshold
        finish(output, manifest)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__)
        write_json(output / "manifest.json", manifest)
        raise
    return accepted.source_type.value_counts().to_dict()


def main():
    from dotenv import load_dotenv
    from neuprint import Client

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--column-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env", override=False)
    token = os.environ.get("NEUPRINT_TOKEN", "").strip()
    if not token:
        parser.error("Set NEUPRINT_TOKEN locally before extraction.")
    try:
        print(json.dumps(run(Client(SERVER, dataset=DATASET, token=token),
                             args.census, args.column_map, args.output), indent=2))
    except Exception as error:
        print(f"Projection audit stopped ({type(error).__name__}).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
