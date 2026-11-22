"""Validate the numeric archive and optionally compare against pinned raw source annotations."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from common import load, metadata


def check():
    data = load()
    assert len(data) == 232
    assert len({r["id"] for r in data}) == 232
    assert len({r["sha256"] for r in data}) == 232
    assert len({r["prompt"] for r in data}) == len({r["group"] for r in data}) == 116
    for left, right in zip(data[::2], data[1::2]):
        assert (left["gen"], right["gen"]) == ("veo", "wan")
        assert left["prompt"] == right["prompt"] and left["group"] == right["group"]
    assert len(metadata(data[::2])["fold_audit"]) == 5
    paths = [Path(k) for k in ["frozen.npz", "frozen4.npz"]]
    for path in paths:
        with np.load(path) as f:
            assert len(f["quality"]) == 232
            assert list(f["ids"]) == [r["id"] for r in data]
            assert f["gram"].shape == (116, 116) and np.isfinite(f["gram"]).all()
            assert np.allclose(f["gram"], f["gram"].T)
            assert np.linalg.eigvalsh(f["gram"]).min() > -1e-7
    report = {
        "clip_count": len(data),
        "veo": metadata(data[::2]),
        "wan": metadata(data[1::2]),
        "reader_pair_counts": {},
        "digit_mass": {},
        "clip_seconds": {},
    }
    for reader in ("answers", "replicate"):
        source = Path("reader", reader + ".txt")
        values = source.read_text().splitlines()
        assert len(values) == 116 and all(
            set(v) <= set("12345") and len(v) == 6 for v in values
        )
        report["reader_pair_counts"][reader] = len(values)
    for model in ("phyjudge", "qwen", "laws_phyjudge"):
        d = list(map(json.loads, Path(model + ".jsonl").read_text().splitlines()))
        m = np.array([v["mass"] for row in d for v in row["scores"].values()])
        report["digit_mass"][model] = {
            "n": len(m),
            "min": float(m.min()),
            "median": float(np.median(m)),
        }
        if model == "phyjudge":
            report["clip_seconds"] = {
                g: sorted({r["seconds"] for r in d if r["id"].endswith(g)})
                for g in ("veo", "wan")
            }
    if len(sys.argv) > 1:
        from sample import read

        folder = Path(sys.argv[1])
        selected = read(folder)
        manifest = json.loads(Path("manifest.json").read_text())
        for origin, row in zip(selected, manifest, strict=True):
            ref = row.copy()
            digest = ref.pop("sha256")
            assert json.loads(json.dumps(origin)) == ref
            assert (
                hashlib.sha256(Path(origin["local"]).read_bytes()).hexdigest() == digest
            )
        print("Cross-checked the source and the local clip checksums.")
    return report


if __name__ == "__main__":
    result = check()
    print(json.dumps(result, indent=2))
