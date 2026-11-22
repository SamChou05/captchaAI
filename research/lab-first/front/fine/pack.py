"""Pack measurements and cross-source targets for analysis, omitting images."""

import json
import sys
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def main(source):
    provenance = read(source / "provenance.json")
    registration = read(source / "registration.json")
    phases = read("angles.json")
    ids = sorted(phases)
    assert set(ids) == set(provenance) == set(registration)
    assert len(ids) == 122
    values = {
        "id": ids,
        "phase": [phases[code] for code in ids],
        "category": [provenance[code]["category"] for code in ids],
        "registration_error": [registration[code]["error"] for code in ids],
    }
    transforms = []
    native_axis_error = []
    geometries = []
    logits = np.full((len(ids), 36, 360), np.nan, dtype=np.float16)
    for i, code in enumerate(ids):
        source_to_oa = np.array(registration[code]["rotation"])
        cosine = np.max(np.abs(source_to_oa[0]))
        native_axis_error.append(np.degrees(np.arccos(np.clip(cosine, 0, 1))))
        source_to_cano = np.array(provenance[code]["cano_pose"]["rotation_matrix"])
        transforms.append(source_to_oa @ np.linalg.inv(source_to_cano))
        with np.load(Path("geometry", code + ".npz")) as geometry:
            geometries.append(dict(geometry))
        for path in Path("logits").glob(code + "-*.npz"):
            with np.load(path) as data:
                assert np.isnan(logits[i, data["indices"]]).all()
                logits[i, data["indices"]] = data["logits"]
    for k in geometries[0]:
        values[k] = [g[k] for g in geometries]
    np.savez_compressed(
        "measurements.npz",
        transforms=transforms,
        native_axis_error=native_axis_error,
        logits=logits,
        **values,
    )
    if len(list(Path("level/geometry").glob("*.npz"))) == len(ids):
        assert read("level/angles.json") == phases
        rows = []
        for code in ids:
            with np.load(Path("level/geometry", code + ".npz")) as row:
                rows.append(dict(row))
        np.savez_compressed(
            "level.npz", id=ids, **{k: [r[k] for r in rows] for k in rows[0]}
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
