"""Compare FC2 input profiles and FB synapse locations across PFL3 neurons."""

import argparse
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .__main__ import begin, finish
from .data import digest, verify_bundle, write_json
from ..connectivity import DATASET, SERVER
from ..pfn import match_metadata
from ..vdeltae_contact_audit import directed_contact_query, standard_mask, PAIR, XYZ


RAW_NAMES = ("raw_contacts.csv", "fb_sites.csv")


def site_query(sources, targets):
    return f"""MATCH (n:Neuron)-[:Contains]->(:SynapseSet)-[:Contains]->(s:Synapse)
WHERE s.FB = true AND ((n.bodyId IN {sorted(map(int, sources))} AND s.type = 'pre')
  OR (n.bodyId IN {sorted(map(int, targets))} AND s.type = 'post'))
RETURN DISTINCT n.bodyId AS bodyId, id(s) AS site_id, s.type AS polarity,
       s.confidence AS confidence, s.location.x AS x, s.location.y AS y, s.location.z AS z
ORDER BY bodyId, site_id"""


def summarize(survey, raw, sites, meta, output):
    goal = pd.read_csv(survey / "fc2_columns.csv").set_index("bodyId")
    pfl3 = pd.read_csv(survey / "pfl3_columns.csv").set_index("bodyId")
    matrix = pd.read_csv(survey / "goal_to_pfl3_matrix.csv", index_col=0)
    matrix.columns = matrix.columns.astype(int)
    if raw.contact_relationship_id.duplicated().any() or not raw.bodyId_pre.isin(goal.index).all() or not raw.bodyId_post.isin(pfl3.index).all():
        raise ValueError("Unexpected or duplicate FC2 contact endpoints.")
    if not raw.synapse_type_pre.eq("pre").all() or not raw.synapse_type_post.eq("post").all():
        raise ValueError("Unexpected contact polarity.")
    if not np.isfinite(raw[[f"{a}_{s}" for a in XYZ for s in ("pre", "post")]].to_numpy()).all():
        raise ValueError("Contact coordinates must be finite.")
    threshold = meta["postHighAccuracyThreshold"]
    accepted = raw.loc[standard_mask(raw, threshold)].copy()
    counts = accepted.groupby(PAIR).size().unstack(fill_value=0).reindex(index=matrix.index, columns=matrix.columns, fill_value=0)
    np.testing.assert_array_equal(counts, matrix)
    if meta["voxelUnits"] != "nanometers":
        raise ValueError("Expected spatial voxel units in nanometers.")
    scale = np.asarray(meta["voxelSize"], dtype=float) / 1000
    if sites.duplicated(["bodyId", "site_id"]).any() or not np.isfinite(sites[XYZ]).all().all():
        raise ValueError("Duplicate or invalid FB sites.")
    expected = sites.bodyId.map(dict.fromkeys(goal.index, "pre") | dict.fromkeys(pfl3.index, "post"))
    if not sites.polarity.eq(expected).all():
        raise ValueError("Unexpected FB site body or polarity.")
    sites = sites.loc[sites.confidence.gt(threshold)]
    centers = sites.groupby("bodyId")[XYZ].median() * scale
    fb = accepted.loc[accepted.FB_post.eq(True)].copy()
    actual_sites = pd.MultiIndex.from_frame(sites[["bodyId", "site_id"]])
    contact_sites = pd.MultiIndex.from_frame(fb[["bodyId_post", "synapse_node_id_post"]])
    if not contact_sites.isin(actual_sites).all():
        raise ValueError("FC2 contacts do not reconcile with the independent FB site query.")
    fb_centers = fb.drop_duplicates(["bodyId_post", "synapse_node_id_post"]).groupby("bodyId_post")[[f"{a}_post" for a in XYZ]].median()
    fb_centers.columns = XYZ
    fb_centers *= scale
    for axis in XYZ:
        pfl3[f"all_fb_input_{axis}_um"] = centers.loc[pfl3.index, axis]
        pfl3[f"fc2_input_{axis}_um"] = fb_centers.loc[pfl3.index, axis]
        goal[f"fb_output_{axis}_um"] = centers.loc[goal.index, axis]
    pfl3["fc2_fb_contacts"] = fb.groupby("bodyId_post").size()
    # Order along the measured native x axis. Make no assumption about whether
    # x increases with the annotation or whether it corresponds to an angle.
    pfl3["x_rank_within_output_side"] = pfl3.groupby("lal_output_side").fc2_input_x_um.rank(method="first").astype(int)
    pfl3.to_csv(output / "pfl3_spatial_centers.csv")
    goal.to_csv(output / "fc2_spatial_centers.csv")
    profile = matrix.div(matrix.sum(axis=0), axis=1)
    comparisons = []
    for a, b in combinations(pfl3.index, 2):
        first, second = pfl3.loc[a], pfl3.loc[b]
        same_side = first.lal_output_side == second.lal_output_side
        rank_gap = abs(first.x_rank_within_output_side - second.x_rank_within_output_side)
        comparisons.append(dict(body_a=a, body_b=b, side_a=first.lal_output_side, side_b=second.lal_output_side,
                                fb_column_a=first.fb_column, fb_column_b=second.fb_column,
                                same_side=same_side, same_annotation=first.fb_column == second.fb_column,
                                rank_gap=rank_gap,
                                fc2_x_separation_um=abs(first.fc2_input_x_um - second.fc2_input_x_um),
                                all_input_x_separation_um=abs(first.all_fb_input_x_um - second.all_fb_input_x_um),
                                profile_total_variation=.5 * abs(profile[a] - profile[b]).sum()))
    pd.DataFrame(comparisons).to_csv(output / "pfl3_pair_comparisons.csv", index=False)
    # Match sides using FC2 body-level profiles alone. The anatomical labels
    # and positions are independent checks on the resulting pairing.
    left = pfl3.loc[pfl3.lal_output_side.eq("L")].sort_index()
    right = pfl3.loc[pfl3.lal_output_side.eq("R")].sort_index()
    if len(left) != 12 or len(right) != 12:
        raise ValueError("Expected twelve PFL3 neurons projecting to each LAL.")
    cost = .5 * np.abs(profile[left.index].to_numpy()[:, :, None]
                       - profile[right.index].to_numpy()[:, None, :]).sum(axis=0)
    left_indices, right_indices = linear_sum_assignment(cost)
    pairs = []
    for i, j in zip(left_indices, right_indices, strict=True):
        a, b = left.iloc[i], right.iloc[j]
        pairs.append(dict(left_body=a.name, right_body=b.name,
                          left_column=a.fb_column, right_column=b.fb_column,
                          left_x_rank=a.x_rank_within_output_side, right_x_rank=b.x_rank_within_output_side,
                          mean_fc2_input_x_um=(a.fc2_input_x_um + b.fc2_input_x_um) / 2,
                          fc2_x_separation_um=abs(a.fc2_input_x_um - b.fc2_input_x_um),
                          all_input_x_separation_um=abs(a.all_fb_input_x_um - b.all_fb_input_x_um),
                          profile_total_variation=cost[i, j]))
    pairs = pd.DataFrame(pairs).sort_values("mean_fc2_input_x_um")
    pairs.insert(0, "mean_x_rank", range(1, len(pairs) + 1))
    pairs.to_csv(output / "pfl3_profile_matched_pairs.csv", index=False)
    # Sort body-level input profiles by actual output and receiver positions.
    ordered_goal = goal.sort_values("fb_output_x_um").index
    ordered_pfl3 = pfl3.sort_values(["lal_output_side", "x_rank_within_output_side"]).index
    profile.loc[ordered_goal, ordered_pfl3].to_csv(output / "ordered_fc2_profiles.csv")
    plot(output, goal, pfl3, fb, profile.loc[ordered_goal, ordered_pfl3], scale)


def plot(output, goal, pfl3, contacts, profile, scale):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), layout="constrained", height_ratios=[1, 2])
    ax = axes[0]
    for side, color in (("L", "tab:blue"), ("R", "tab:orange")):
        cells = pfl3.loc[pfl3.lal_output_side.eq(side)].sort_values("x_rank_within_output_side")
        for cell in cells.itertuples():
            x = contacts.loc[contacts.bodyId_post.eq(cell.Index), "x_post"] * scale[0]
            ax.scatter(x, np.full(len(x), cell.x_rank_within_output_side + (.13 if side == "L" else -.13)),
                       s=3, alpha=.12, color=color)
        ax.scatter(cells.fc2_input_x_um, cells.x_rank_within_output_side, label=f"LAL {side}", color=color, s=22)
    ax.set(xlabel="Native x coordinate (µm)", ylabel="PFL3 x rank within side", title="FC2 contacts onto PFL3 in the fan-shaped body")
    ax.set_yticks(range(1, 13))
    ax.legend()
    ax = axes[1]
    im = ax.imshow(profile.to_numpy(), aspect="auto", cmap="magma", interpolation="nearest")
    labels = [f"{pfl3.loc[b, 'lal_output_side']}:C{pfl3.loc[b, 'fb_column']}\n{b}" for b in profile.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set(xlabel="PFL3 output side, annotated column and body ID", ylabel="FC2 bodies ordered by median output x",
           title="Fraction of each PFL3 neuron's FC2 contacts from each FC2 body")
    ax.axvline(11.5, color="white", lw=.7)
    fig.colorbar(im, ax=ax, label="Contact fraction")
    fig.savefig(output / "fc2_pfl3_column_profiles.png", dpi=170)
    plt.close(fig)


def run(survey, output, contacts_from=None):
    survey = Path(survey).resolve()
    survey_sha = digest(survey / "manifest.json")
    manifest = verify_bundle(survey)
    if manifest["kind"] != "home_vector_pfl3_anatomy_v1":
        raise ValueError("Require the verified PFL3 anatomical survey.")
    snapshot = manifest["snapshot"]
    goal = pd.read_csv(survey / "fc2_columns.csv")
    pfl3 = pd.read_csv(survey / "pfl3_columns.csv")
    output, record = begin(output, "home_vector_fc2_column_audit_v1", survey=str(survey), survey_manifest_sha256=survey_sha)
    record["snapshot"] = snapshot
    try:
        if contacts_from is not None:
            archive = Path(contacts_from).resolve()
            archive_sha = digest(archive / "manifest.json")
            saved = verify_bundle(archive)
            if saved["kind"] != record["kind"] or saved["settings"]["survey_manifest_sha256"] != survey_sha:
                raise ValueError("Require archived contacts for the same anatomical survey.")
            meta = saved["dataset_metadata"]
            for name in RAW_NAMES:
                (output / name).write_bytes((archive / name).read_bytes())
                if digest(output / name) != saved["artifacts"][name]:
                    raise ValueError("Archived data failed verification.")
            if digest(archive / "manifest.json") != archive_sha:
                raise ValueError("Archive changed during copying.")
            record["settings"].update(contacts_from=str(archive), contacts_from_sha256=archive_sha)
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
                raise ValueError("Live snapshot differs from the survey.")
            queries = {"raw_contacts.csv": directed_contact_query(goal.bodyId, pfl3.bodyId),
                       "fb_sites.csv": site_query(goal.bodyId, pfl3.bodyId)}
            record["queries"] = queries
            for name, query in queries.items():
                client.fetch_custom(query).to_csv(output / name, index=False)
            match_metadata(fetch_meta(client=client), meta)
        record["dataset_metadata"] = {name: meta[name] for name in ("uuid", "latestMutationId", "voxelUnits", "voxelSize", "postHighAccuracyThreshold")}
        summarize(survey, pd.read_csv(output / RAW_NAMES[0]), pd.read_csv(output / RAW_NAMES[1]), meta, output)
        verify_bundle(survey)
        if digest(survey / "manifest.json") != survey_sha:
            raise ValueError("Anatomical survey changed during analysis.")
        finish(output, record)
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        write_json(output / "manifest.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contacts-from", type=Path)
    args = parser.parse_args()
    run(args.survey, args.output, args.contacts_from)


if __name__ == "__main__":
    main()
