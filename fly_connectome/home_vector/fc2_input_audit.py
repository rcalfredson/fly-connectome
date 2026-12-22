"""Inventory all anatomical inputs to FC2 using the archived MaleCNS survey."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .__main__ import begin, fail, finish, load
from .data import digest, verify_bundle
from .pfl3_anatomy import GOAL_TYPES, validate_pairs
from ..inputs import UNTYPED


def summarize(circuit, incoming, fc2, output):
    targets = fc2.set_index("bodyId")
    edges = incoming.loc[incoming.bodyId_post.isin(targets.index)].copy()
    validate_pairs(edges, "bodyId_post", targets.index)
    received = edges.groupby("bodyId_post").weight.sum().reindex(targets.index, fill_value=0)
    if not received.eq(targets.post).all():
        raise ValueError("Incoming FC2 totals differ from annotated postsynaptic counts.")
    edges["source_type"] = edges.type.fillna(UNTYPED)
    edges["transmitter"] = edges.consensusNt.fillna("unclear")
    edges["target_type"] = edges.bodyId_post.map(targets.type)
    edges["target_column"] = edges.bodyId_post.map(targets.fb_column)
    edges["source_group"] = "other"
    for group, ids in (("recurrent", circuit.dynamic_ids), ("PFN", circuit.input_ids),
                       ("FC2", targets.index)):
        edges.loc[edges.bodyId_pre.isin(ids), "source_group"] = group
    edges["target_input_fraction"] = edges.weight / edges.bodyId_post.map(targets.post)
    totals = targets.groupby("type").post.sum()
    for name, keys in (
        ("input_groups", ["source_group"]),
        ("transmitter_counts", ["source_group", "transmitter"]),
        ("population_counts", ["source_group", "source_type", "transmitter"]),
    ):
        table = edges.groupby([*keys, "target_type"], as_index=False).agg(
            contacts=("weight", "sum"), pairs=("weight", "size"),
            source_cells=("bodyId_pre", "nunique"), target_cells=("bodyId_post", "nunique"))
        table["fraction_target_inputs"] = table.contacts / table.target_type.map(totals)
        table.to_csv(output / f"{name}.csv", index=False)
    columns = edges.groupby(["source_group", "source_type", "transmitter", "bodyId_pre",
                             "target_type", "target_column"], as_index=False).weight.sum()
    columns.to_csv(output / "source_body_column_contacts.csv", index=False)

    # Per-neuron concentration measures how broadly the contacts span the
    # provisional FC2 angular map, with zero for a balanced full-circle profile.
    # It is an anatomical statistic; no presynaptic tuning is assumed.
    metadata = edges[["bodyId_pre", "source_type", "transmitter", "source_group", "instance"]].drop_duplicates()
    if metadata.bodyId_pre.duplicated().any():
        raise ValueError("Inconsistent presynaptic metadata.")
    rows = []
    for name in ("all", *GOAL_TYPES):
        members = targets if name == "all" else targets.loc[targets.type.eq(name)]
        subset = edges.loc[edges.bodyId_post.isin(members.index)]
        matrix = subset.pivot(index="bodyId_pre", columns="bodyId_post", values="weight").reindex(
            columns=members.index).fillna(0.)
        counts = matrix.to_numpy()
        total = counts.sum(axis=1)
        phases = np.exp(1j * np.deg2rad(members.spatial_preferred_deg.to_numpy()))
        resultant = counts @ phases / total
        fractions = counts / members.post.to_numpy()
        profile_mean = fractions.mean(axis=1)
        table = pd.DataFrame(dict(bodyId_pre=matrix.index, target_type=name, contacts=total.astype(int),
                                  target_cells=(counts > 0).sum(axis=1), available_cells=len(members),
                                  angular_concentration=np.abs(resultant),
                                  contact_weighted_angle_deg=np.rad2deg(np.angle(resultant)),
                                  mean_target_input_fraction=profile_mean,
                                  target_input_fraction_cv=fractions.std(axis=1) / profile_mean))
        rows.append(table.merge(metadata, on="bodyId_pre", validate="many_to_one"))
    profiles = pd.concat(rows, ignore_index=True)
    profiles.to_csv(output / "source_body_profiles.csv", index=False)
    summary = profiles.groupby(["source_group", "source_type", "transmitter", "target_type"], as_index=False).agg(
        contacts=("contacts", "sum"), source_cells=("bodyId_pre", "size"),
        median_target_cells=("target_cells", "median"),
        median_angular_concentration=("angular_concentration", "median"),
        median_target_input_fraction_cv=("target_input_fraction_cv", "median"))
    summary.sort_values(["target_type", "contacts"], ascending=[True, False]).to_csv(
        output / "population_profiles.csv", index=False)
    edges[["bodyId_pre", "bodyId_post", "source_group", "source_type", "transmitter", "target_type",
           "target_column", "weight", "target_input_fraction"]].to_csv(output / "fc2_incoming_contacts.csv", index=False)


def run(source, survey, goal_input, output):
    source, survey, goal_input = (Path(p).resolve() for p in (source, survey, goal_input))
    hashes = {str(p): digest(p / "manifest.json") for p in (source, survey, goal_input)}
    sm, gm = [verify_bundle(p) for p in (survey, goal_input)]
    if (sm["kind"] != "home_vector_pfl3_anatomy_v1"
            or gm["kind"] != "home_vector_fc2_goal_input_v1"
            or sm["settings"]["source_manifest_sha256"] != hashes[str(source)]
            or gm["settings"]["inputs"].get(str(survey)) != hashes[str(survey)]):
        raise ValueError("Require matching archived circuit, anatomy and goal-input bundles.")
    circuit, _, _ = load(source)
    fc2 = pd.read_csv(goal_input / "fc2_preferred_angles.csv")
    archived = pd.read_csv(survey / "fc2_columns.csv")
    if fc2.bodyId.duplicated().any() or set(fc2.type) != set(GOAL_TYPES):
        raise ValueError("Require distinct mapped FC2 bodies from all three types.")
    fields = ["type", "post", "fb_column"]
    pd.testing.assert_frame_equal(fc2.set_index("bodyId")[fields].sort_index(),
                                  archived.set_index("bodyId")[fields].sort_index())
    if not np.isfinite(fc2.spatial_preferred_deg).all():
        raise ValueError("Require finite FC2 preferred angles.")
    output, record = begin(output, "home_vector_fc2_input_audit_v1", inputs=hashes,
                           angular_map="spatial FC2 prescription",
                           concentration="magnitude of contact-weighted circular mean",
                           fraction_cv="SD/mean of per-target input fractions including unconnected targets")
    try:
        summarize(circuit, pd.read_csv(survey / "incoming.csv"), fc2, output)
        for path, sha in hashes.items():
            verify_bundle(path)
            if digest(Path(path) / "manifest.json") != sha:
                raise ValueError("An audit input changed during analysis.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--goal-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.survey, args.goal_input, args.output)


if __name__ == "__main__":
    main()
