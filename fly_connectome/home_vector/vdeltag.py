"""Extract vDeltaG contacts and prepare verified home-vector population extensions."""

import json
from pathlib import Path
import shutil

from .data import Circuit, digest, verify_bundle, write_json
from .vdeltaf import extend, main


def prepare(source, anatomy, output, population="vDeltaG"):
    from .__main__ import begin, fail, finish

    source, anatomy, output = (Path(path).resolve() for path in (source, anatomy, output))
    for archive in (source, anatomy):
        if output.is_relative_to(archive) or archive.is_relative_to(output):
            raise ValueError("Output must be separate from the prepared source and anatomy.")
    source_sha = digest(source / "manifest.json")
    anatomy_sha = digest(anatomy / "manifest.json")
    manifest = verify_bundle(source)
    if manifest["kind"] != "home_vector_prepared_v1":
        raise ValueError("Require a prepared home-vector bundle.")
    base = Circuit(**json.loads((source / "circuit.json").read_text()))
    provenance = json.loads((source / "sources.json").read_text())
    circuit, provenance = extend(base, provenance, anatomy, population=population, source_sha=source_sha)
    output, record = begin(
        output, "home_vector_prepared_v1", **dict(
            manifest["settings"], source=str(source), source_manifest_sha256=source_sha,
            anatomy=str(anatomy), anatomy_manifest_sha256=anatomy_sha,
            circuit_variant=provenance["circuit_variant"],
        ),
    )
    try:
        for name in manifest["artifacts"]:
            if name not in {"circuit.json", "sources.json"}:
                shutil.copyfile(source / name, output / name)
        write_json(output / "circuit.json", circuit.as_dict())
        write_json(output / "sources.json", provenance)
        verify_bundle(anatomy)
        if digest(anatomy / "manifest.json") != anatomy_sha:
            raise ValueError(f"The {population} anatomy changed during preparation.")
        finish(output, record)
    except Exception as error:
        fail(output, record, error)
        raise
    return dict(output=str(output), added_neurons=len(circuit.dynamic_ids) - len(base.dynamic_ids),
                added_edges=len(circuit.edges) - len(base.edges), edges=len(circuit.edges))


if __name__ == "__main__":
    raise SystemExit(main("vDeltaG"))
