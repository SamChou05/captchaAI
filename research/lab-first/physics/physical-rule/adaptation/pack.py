"""Store sufficient feature inner products without copying source videos or model weights."""

import argparse
import json
from pathlib import Path

import numpy as np


def gram(x):
    x = np.array(x, dtype=np.float64)
    x -= x[:128].mean(axis=0)
    return (x @ x[:128].T).astype(np.float32)


def run(probe=None, size=224):
    rows = list(map(json.loads, Path("blind_manifest.jsonl").read_text().splitlines()))
    ids = [r["id"] for r in rows]
    data = {"ids": np.array(ids)}
    if size == 224:
        with np.load("dino.npz") as d:
            assert list(d["id"]) == ids
            data["dino"] = gram(d["feature"])
        hashes = json.loads(Path("hashes.json").read_text())
        data["sha256"] = np.array([hashes[i]["sha256"] for i in ids])
        timing = json.loads(Path("timings.json").read_text())
        seconds = {r["id"]: r["frames"] / r["rate"] for r in timing}
        data["seconds"] = np.array([seconds[i] for i in ids])
    elif not probe:
        raise ValueError("High-resolution export requires a PhyProbe score directory.")
    if probe:
        vals = []
        features = []
        for key in ids:
            with np.load(Path(probe) / (key + ".npz")) as scores:
                assert len(scores["indices"]) == 4 and scores["size"] == size
                vals.append(float(scores["raw"]))
                features.append(scores["features"])
        data["phy_raw"] = np.array(vals)
        data["pe"] = gram(features)
    out = "features.npz" if size == 224 else "phyprobe480.npz"
    np.savez_compressed(out, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", nargs="?")
    parser.add_argument("--size", type=int, choices=(224, 480), default=224)
    args = parser.parse_args()
    run(args.probe, args.size)
