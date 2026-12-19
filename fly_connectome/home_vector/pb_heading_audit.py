"""Compare compass input anatomy with the existing PFN heading convention."""

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .__main__ import begin, finish, load
from .data import digest, verify_bundle, write_json
from .pfl3_anatomy import HEADING_TYPES, validate_pairs
from ..circuit_extension import neuron_query, save_raw
from ..connectivity import DATASET, SERVER
from ..pfn import match_metadata


def wrap(angle):
    return (angle + 180) % 360 - 180


def pb_angles(side, glomerulus):
    """Lu et al. PFN convention, extended provisionally to compass annotations."""
    return wrap(np.where(side == "L", 1, -1) * (glomerulus - 5) * 45)


def phase(vector):
    return float(wrap(np.rad2deg(np.angle(vector)))) if abs(vector) > 1e-12 else np.nan


def contact_query(sources, targets):
    return f"""MATCH (s:Neuron)-[e:ConnectsTo]->(t:Neuron)
WHERE s.bodyId IN {sorted(map(int, sources))} AND t.bodyId IN {sorted(map(int, targets))}
AND e.weight >= 1
RETURN s.bodyId AS bodyId_pre, t.bodyId AS bodyId_post, e.weight AS weight, e.roiInfo AS roiInfo
ORDER BY bodyId_pre, bodyId_post"""


def summarize(circuit, survey, pfn, edges, output):
    compass = pd.read_csv(survey / "neurons.csv")
    compass = compass.loc[compass.type.isin(HEADING_TYPES)].copy()
    epg = compass.loc[compass.type.isin(("EPG", "EPGt"))].copy()
    delta = compass.loc[compass.type.eq("Delta7")].copy()
    pfl3 = pd.read_csv(survey / "pfl3_columns.csv")
    pfn = pfn.set_index("bodyId").loc[circuit.input_ids].reset_index()
    if pfn.type.tolist() != circuit.input_types:
        raise ValueError("PFN identities differ from the prepared circuit.")
    for table in (epg, pfn):
        pb = table.instance.str.extract(r"_([LR])(\d+)(?:_|$)")
        if pb.isna().any().any():
            raise ValueError("Unexpected PB annotation.")
        table["pb_side"] = pb[0]
        table["pb_glomerulus"] = pb[1].astype(int)
        table["heading_deg"] = pb_angles(table.pb_side, table.pb_glomerulus)
    if not np.array_equal(pfn.heading_deg, circuit.preferred_heading_deg):
        raise ValueError("PB angles disagree with the existing PFN prescription.")
    ids = pd.concat([pfn, delta, pfl3]).bodyId
    validate_pairs(edges, "bodyId_post", ids)
    if not edges.bodyId_pre.isin(compass.bodyId).all():
        raise ValueError("Unexpected presynaptic identity.")
    old = pd.read_csv(survey / "incoming.csv")
    old = old.loc[old.bodyId_pre.isin(compass.bodyId) & old.bodyId_post.isin(pfl3.bodyId)]
    keys = ["bodyId_pre", "bodyId_post", "weight"]
    pd.testing.assert_frame_equal(old[keys].sort_values(keys).reset_index(drop=True),
                                  edges.loc[edges.bodyId_post.isin(pfl3.bodyId), keys].sort_values(keys).reset_index(drop=True))
    edges = edges.copy()
    edges["source_type"] = edges.bodyId_pre.map(compass.set_index("bodyId").type)
    edges["target_type"] = edges.bodyId_post.map(pd.concat([pfn, delta, pfl3]).set_index("bodyId").type)
    edges["pb_contacts"] = edges.roiInfo.map(lambda value: json.loads(value).get("PB", {}).get("post", 0))
    edges.groupby(["source_type", "target_type"], as_index=False).agg(
        contacts=("weight", "sum"), pb_contacts=("pb_contacts", "sum"), pairs=("weight", "size"),
        source_cells=("bodyId_pre", "nunique"), target_cells=("bodyId_post", "nunique")
    ).to_csv(output / "projection_counts.csv", index=False)
    epg.to_csv(output / "epg_heading_map.csv", index=False)
    pfn.to_csv(output / "pfn_heading_map.csv", index=False)

    # A normalized cosine input profile has this complex first harmonic (up to
    # a common factor). Its angle is the heading of maximal input. Treat Delta7
    # output as inhibitory for the static downstream prediction.
    vectors = dict(zip(epg.bodyId, np.exp(1j * np.deg2rad(epg.heading_deg)), strict=True))
    delta_rows = []
    for cell in delta.itertuples(index=False):
        inputs = edges.loc[edges.bodyId_post.eq(cell.bodyId) & edges.bodyId_pre.isin(vectors)]
        total = int(inputs.pb_contacts.sum())
        if total == 0:
            raise ValueError(f"No PB EPG input for Delta7 body {cell.bodyId}.")
        vector = sum(vectors[row.bodyId_pre] * row.pb_contacts for row in inputs.itertuples()) / total
        glomeruli = cell.instance.split("_")[1]
        sites = re.findall(r"([LR])(\d+)", glomeruli)
        if not sites:
            raise ValueError("Unexpected Delta7 output annotation.")
        angles = pb_angles(np.array([s for s, _ in sites]), np.array([int(g) for _, g in sites]))
        output_phase = phase(np.exp(1j * np.deg2rad(angles)).mean())
        delta_rows.append(dict(bodyId=cell.bodyId, instance=cell.instance, epg_pb_contacts=total,
                               epg_input_peak_deg=phase(vector), epg_input_modulation=abs(vector),
                               predicted_release_peak_deg=phase(-vector), annotated_output_phase_deg=output_phase,
                               release_minus_annotation_deg=wrap(phase(-vector) - output_phase)))
    delta_map = pd.DataFrame(delta_rows)
    delta_map.to_csv(output / "delta7_heading_map.csv", index=False)
    inhibitory = {row.bodyId: -row.epg_input_modulation * np.exp(1j * np.deg2rad(row.epg_input_peak_deg))
                  for row in delta_map.itertuples()}
    # For downstream cells keep excitation and inhibition visible separately.
    predictions = []
    pfl3["heading_deg"] = pb_angles(pfl3.pb_side, pfl3.pb_glomerulus)
    for cell in pd.concat([pfn, pfl3]).itertuples(index=False):
        inputs = edges.loc[edges.bodyId_post.eq(cell.bodyId)]
        direct = sum(vectors[row.bodyId_pre] * row.pb_contacts for row in inputs.itertuples()
                     if row.bodyId_pre in vectors)
        indirect = sum(inhibitory[row.bodyId_pre] * row.pb_contacts for row in inputs.itertuples()
                       if row.bodyId_pre in inhibitory)
        combined = direct + indirect
        predictions.append(dict(bodyId=cell.bodyId, type=cell.type, instance=cell.instance,
                                pb_side=cell.pb_side, pb_glomerulus=cell.pb_glomerulus,
                                annotation_heading_deg=cell.heading_deg,
                                epg_drive_peak_deg=phase(direct), epg_drive_modulation=abs(direct),
                                delta7_drive_peak_deg=phase(indirect), delta7_drive_modulation=abs(indirect),
                                combined_drive_peak_deg=phase(combined), combined_drive_modulation=abs(combined),
                                combined_minus_annotation_deg=wrap(phase(combined) - cell.heading_deg)))
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(output / "target_heading_predictions.csv", index=False)
    summary = []
    for kind, members in predictions.groupby("type"):
        for drive in ("epg", "delta7", "combined"):
            error = wrap(members[f"{drive}_drive_peak_deg"] - members.annotation_heading_deg)
            summary.append(dict(type=kind, drive=drive, cells=error.count(),
                                median_absolute_offset_deg=error.abs().median(),
                                max_absolute_offset_deg=error.abs().max(),
                                left_median_offset_deg=error[members.pb_side.eq("L")].median(),
                                right_median_offset_deg=error[members.pb_side.eq("R")].median()))
    pd.DataFrame(summary).to_csv(output / "heading_offset_summary.csv", index=False)


def run(source, survey, output, contacts_from=None):
    source, survey = Path(source).resolve(), Path(survey).resolve()
    source_sha, survey_sha = digest(source / "manifest.json"), digest(survey / "manifest.json")
    circuit, _, _ = load(source)
    snapshot = json.loads((source / "sources.json").read_text())["snapshot"]
    surveyed = verify_bundle(survey)
    if surveyed["snapshot"] != snapshot or surveyed["settings"]["source_manifest_sha256"] != source_sha:
        raise ValueError("Survey must match the prepared circuit and MaleCNS snapshot.")
    compass = pd.read_csv(survey / "neurons.csv")
    sources = compass.loc[compass.type.isin(HEADING_TYPES), "bodyId"].tolist()
    targets = circuit.input_ids + compass.loc[compass.type.isin(("Delta7", "PFL3")), "bodyId"].tolist()
    output, record = begin(output, "home_vector_pb_heading_audit_v1", source=str(source),
                           source_manifest_sha256=source_sha, survey=str(survey), survey_manifest_sha256=survey_sha)
    record["snapshot"] = snapshot
    try:
        if contacts_from is not None:
            archive = Path(contacts_from).resolve()
            manifest = verify_bundle(archive)
            if (manifest["kind"] != record["kind"] or manifest["snapshot"] != snapshot
                    or manifest["settings"]["source_manifest_sha256"] != source_sha
                    or manifest["settings"]["survey_manifest_sha256"] != survey_sha):
                raise ValueError("Require a matching archived PB survey.")
            for name in ("pfn_neurons.csv", "compass_contacts.csv"):
                (output / name).write_bytes((archive / name).read_bytes())
                if digest(output / name) != manifest["artifacts"][name]:
                    raise ValueError("Archived contacts failed verification.")
            record["settings"]["contacts_from"] = str(archive)
            record["settings"]["contacts_from_sha256"] = digest(archive / "manifest.json")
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
            queries = dict(pfn_neurons=neuron_query(("PFNd", "PFNv")), compass_contacts=contact_query(sources, targets))
            record["queries"] = queries
            for name, query in queries.items():
                save_raw(output / f"{name}.csv", client.fetch_custom(query))
            match_metadata(fetch_meta(client=client), meta)
        summarize(circuit, survey, pd.read_csv(output / "pfn_neurons.csv"),
                  pd.read_csv(output / "compass_contacts.csv"), output)
        verify_bundle(survey)
        if digest(survey / "manifest.json") != survey_sha:
            raise ValueError("Anatomical survey changed during PB analysis.")
        finish(output, record)
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        write_json(output / "manifest.json", record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contacts-from", type=Path)
    args = parser.parse_args()
    run(args.source, args.survey, args.output, args.contacts_from)


if __name__ == "__main__":
    main()
