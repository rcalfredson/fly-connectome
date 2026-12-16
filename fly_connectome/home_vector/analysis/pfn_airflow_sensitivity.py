"""Audit airborne movement cues for a velocity ambiguity in the walking encoder."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..__main__ import begin, fail, finish
from ..data import Circuit, digest, encode, verify_bundle
from ..pfn_hdeltag import verify_census
from .reliable_evaluation import csv_rows

MODEL = "https://github.com/nagellab/Mayetal2026/blob/main/Python/PFN_Model_Predictions/PFN_model.py"
WIND_SPEEDS = (0., .1, 1., 5., 20., 45., 60.)  # cm/s
TEST_SPEEDS = (20., 45., 60.)  # May et al. imaging conditions
HEADINGS = range(0, 360, 60)
TARGETS = ("hDeltaC", "vDeltaE")
TYPES = ("PFNa", "PFNp_c")


def unit(angle):
    radians = np.deg2rad(angle)
    return np.stack((np.cos(radians), np.sin(radians)), axis=-1)


def air_from(velocities_mm_s, heading, wind_from_deg, wind_cm_s):
    """Vector pointing toward the source of the apparent wind, in body coordinates."""
    return wind_cm_s * unit(wind_from_deg - heading) + velocities_mm_s / 10.


def airflow_features(vectors):
    """Published model's static airflow tuning terms, left then right PB half."""
    speed = np.linalg.norm(vectors, axis=-1)
    angle = np.arctan2(vectors[..., 1], vectors[..., 0])
    ipsilateral = np.stack((-angle, angle), axis=-1)
    a_cos = np.cos(ipsilateral - 1.12)
    pc_cos = np.cos(ipsilateral - .97)
    return {
        "PFNa": 1.34 * -np.expm1(-speed[..., None]) * (a_cos**2 - .57 * a_cos + .48),
        "PFNp_c": 1.16 * -np.expm1(-.01 * speed[..., None]) * (pc_cos + 2.6),
    }


def ambiguous_pairs(circuit):
    """Replay the archived 122°/132° pair and its leftward mirror."""
    directions = np.array([122., 132.])
    velocity = unit(directions) / np.cos(np.deg2rad(directions - 137.))[:, None]
    pairs = {"rightward": velocity, "leftward": velocity * [1, -1]}
    for sides in pairs.values():
        for heading in HEADINGS:
            controls = np.column_stack((np.full(2, heading), sides))
            rates = encode(circuit, controls).astype(np.float32)
            np.testing.assert_array_equal(rates[0], rates[1])
    return pairs


def pfna_projection(census):
    """Build a contact-weighted approximation from the 56 annotated PFNa cells."""
    rows = pd.read_csv(census / "incoming_connections.csv")
    receivers = pd.read_csv(census / "targets.csv").set_index("bodyId")["type"]
    rows = rows.loc[rows.type.eq("PFNa")].copy()
    neurons = rows[["bodyId_pre", "instance"]].drop_duplicates().set_index("bodyId_pre")
    fields = neurons.instance.str.extract(r"_([LR])([1-9])_C\d+$")
    mapped = fields.dropna()
    hemisphere = mapped[0].eq("R").to_numpy(dtype=int)
    glomerulus = mapped[1].astype(int).to_numpy()
    preferred_heading = np.where(hemisphere == 0, glomerulus - 5, 5 - glomerulus) * 45.
    projections = {}
    coverage = []
    for kind in TARGETS:
        contacts = rows.loc[rows.bodyId_post.map(receivers).eq(kind)]
        receiver_ids = receivers.loc[receivers.eq(kind)].index
        counts = contacts.pivot(index="bodyId_pre", columns="bodyId_post", values="weight")
        counts = counts.reindex(index=mapped.index, columns=receiver_ids).fillna(0).to_numpy(dtype=float)
        total = int(contacts.weight.sum())
        projections[kind] = counts / (total / len(receiver_ids))
        coverage.append(dict(target_type=kind, annotated_sources=len(mapped), all_sources=len(neurons),
                             included_contacts=int(counts.sum()), total_contacts=total))
    return hemisphere, preferred_heading, projections, coverage


def analyze(pairs, anatomy):
    hemisphere, preferred, projections, _ = anatomy
    angles = np.arange(360)
    reference = airflow_features(np.concatenate([speed * unit(angles) for speed in TEST_SPEEDS]))
    scale = {kind: np.max(np.linalg.norm(value, axis=-1)) for kind, value in reference.items()}
    rows = []
    for pair, velocity in pairs.items():
        for heading in HEADINGS:
            heading_rates = .5 * (1 + np.cos(np.deg2rad(heading - preferred)))
            for speed in WIND_SPEEDS:
                for wind_from in range(0, 360, 30) if speed else (0,):
                    airflow = air_from(velocity, heading, wind_from, speed)
                    amplitude = airflow_features(airflow)
                    speed_a, speed_b = np.linalg.norm(airflow, axis=-1)
                    angle_a, angle_b = np.rad2deg(np.arctan2(airflow[:, 1], airflow[:, 0]))
                    row = dict(pair=pair, initial_heading_deg=heading, ambient_wind_cm_s=speed,
                               wind_from_deg=wind_from, apparent_speed_a_cm_s=speed_a,
                               apparent_speed_b_cm_s=speed_b,
                               apparent_angle_difference_deg=abs((angle_b - angle_a + 180) % 360 - 180))
                    for kind, values in amplitude.items():
                        difference = values[1] - values[0]
                        row[f"{kind}_difference_pct_reference_peak"] = 100 * np.linalg.norm(difference) / scale[kind]
                    # Isolate amplitude transfer with the existing compass phase convention.
                    pfna_delta = (amplitude["PFNa"][1] - amplitude["PFNa"][0])[hemisphere] * heading_rates
                    for kind, matrix in projections.items():
                        projected = pfna_delta @ matrix
                        row[f"PFNa_to_{kind}_input_delta_rms"] = np.sqrt(np.mean(projected**2))
                    rows.append(row)
    return rows


def summarize(rows):
    summaries = []
    for speed in WIND_SPEEDS:
        group = [r for r in rows if r["ambient_wind_cm_s"] == speed]
        fields = ["apparent_angle_difference_deg", *[f"{t}_difference_pct_reference_peak" for t in TYPES],
                  *[f"PFNa_to_{t}_input_delta_rms" for t in TARGETS]]
        summaries.append(dict(ambient_wind_cm_s=speed, comparisons=len(group),
                              **{f"{stat}_{key}": float(func([r[key] for r in group]))
                                 for key in fields for stat, func in (("median", np.median), ("max", np.max))}))
    return summaries


def plot(output, summaries):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6), layout="constrained")
    speeds = [r["ambient_wind_cm_s"] for r in summaries]
    x = np.arange(len(speeds))
    for ax, kind, title in zip(axes[:2], TYPES, ("PFNa", "PFNp_c"), strict=True):
        key = f"{kind}_difference_pct_reference_peak"
        ax.plot(x, [r[f"median_{key}"] for r in summaries], marker="o", label="Median")
        ax.plot(x, [r[f"max_{key}"] for r in summaries], marker="^", ls="--", label="Maximum")
        ax.set(title=title, ylabel="Pair difference (% of reference peak)")
    for target in TARGETS:
        key = f"PFNa_to_{target}_input_delta_rms"
        axes[2].plot(x, [r[f"median_{key}"] for r in summaries], marker="o", label=target)
    axes[2].set(title="PFNa amplitude projected to targets", ylabel="Median RMS input difference (model units)")
    for ax in axes:
        ax.set(xlabel="Ambient wind (cm/s)", xticks=x, xticklabels=[f"{s:g}" for s in speeds])
        ax.grid(alpha=.2)
    axes[0].legend()
    axes[2].legend()
    fig.savefig(output / "pfn_airflow_sensitivity_by_wind_speed.png", dpi=180)
    plt.close(fig)


def run(source, census, output):
    verify_bundle(source)
    provenance = json.loads((source / "sources.json").read_text())
    verify_census(census, provenance["snapshot"])
    circuit = Circuit(**json.loads((source / "circuit.json").read_text()))
    pairs = ambiguous_pairs(circuit)
    anatomy = pfna_projection(census)
    output, manifest = begin(output, "home_vector_pfn_airflow_sensitivity_v1",
                             source=str(source), source_manifest_sha256=digest(source / "manifest.json"),
                             census=str(census), census_manifest_sha256=digest(census / "manifest.json"),
                             tuning_source=MODEL, reference_speeds_cm_s=TEST_SPEEDS,
                             target_projection="PFNa only, amplitude, fixed compass phase, annotated PB cells",
                             analysis_sha256=digest(__file__))
    try:
        rows = analyze(pairs, anatomy)
        summaries = summarize(rows)
        csv_rows(output / "pair_sensitivity.csv", rows)
        csv_rows(output / "wind_speed_summary.csv", summaries)
        csv_rows(output / "projection_coverage.csv", anatomy[-1])
        plot(output, summaries)
        finish(output, manifest)
    except Exception as error:
        fail(output, manifest, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.census, args.output)


if __name__ == "__main__":
    main()
