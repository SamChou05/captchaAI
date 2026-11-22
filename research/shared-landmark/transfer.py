"""Score Princeton landmark selection against an independent NIST study on identical shapes."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import BUDGETS, FOLDS, RADIUS
from prepare import SHA, mesh

NIST_SHA = "01e342b04dfe7c44ca1a0bc34c937385ca1a8a107877267a55ab2d56637f1a9e"


def alignments(princeton, nist):
    shapes = defaultdict(list)
    with ZipFile(princeton) as archive:
        for i in range(1, 401):
            pts, _ = mesh(archive, i)
            shapes[len(pts)].append((i, pts))
    with ZipFile(nist) as archive:
        assets = ZipFile(BytesIO(archive.read("3DInterestPoint/MODEL_DATASET.zip")))
        marks = ZipFile(
            BytesIO(archive.read("3DInterestPoint/HUMAN_SUBJECTs_INTEREST_POINTS.zip"))
        )
    for filename in assets.namelist():
        if not filename.endswith(".mat"):
            continue
        name = Path(filename).stem
        v = loadmat(BytesIO(assets.read(filename)))["V"]
        centered = v - v.mean(0)
        for i, pts in shapes[len(v)]:
            rot, s = orthogonal_procrustes(centered, pts - pts.mean(0))
            transform = rot * s / (centered**2).sum()
            shift = pts.mean(0) - v.mean(0) @ transform
            error = np.linalg.norm(v @ transform + shift - pts, axis=1).max()
            if error > 0.0001:
                continue
            per_user = []
            for f in marks.namelist():
                if f.endswith("-" + name + "_points.txt"):
                    raw = np.loadtxt(BytesIO(marks.read(f)), delimiter=",", ndmin=2)
                    assert (raw[:, 3] == 1).all()
                    per_user.append(raw[:, :3] @ transform + shift)
            yield i - 1, name, error, per_user


def stats(d):
    draw = np.random.default_rng(625).integers(len(d), size=(10000, len(d)))
    return {
        "mean": np.mean(d),
        "interval": np.quantile(d[draw].mean(1), [0.025, 0.975]).tolist(),
    }


def run(princeton, nist, data, priors, weights):
    rng = np.random.default_rng(627)
    rows = []
    for i, name, error, per_user in alignments(princeton, nist):
        v = data["candidates"][i]
        votes = np.array([cKDTree(p).query(v)[0] for p in per_user])
        target = (votes <= RADIUS).mean(0)
        n = int(data["n"][i])
        d = data["distances"][i, 0, :n]
        kernel = np.exp(-0.5 * (d / RADIUS) ** 2)
        split = FOLDS[i]
        prior = priors[split, i, 1]
        row = {
            "mesh": i + 1,
            "name": name,
            "error": error,
            "sessions": len(votes),
            "prior": target[prior.argmax()],
            "hindsight": target.max(),
        }
        samples = np.array([rng.permutation(n)[:5] for _ in range(256)])
        for k in BUDGETS:
            support = kernel[samples[:, :k]].mean(1)
            w = weights[str(k)][split]
            point = (prior + w * support).argmax(-1)
            row[f"pilot{k}"] = target[point].mean()
        rows.append(row)
    levels = ["prior", "pilot1", "pilot3", "pilot5", "hindsight"]
    table = {k: 100 * np.array([r[k] for r in rows]) for k in levels}
    return {
        "meshes": len(rows),
        "sessions": sum(r["sessions"] for r in rows),
        "score_pct": {k: v.mean() for k, v in table.items()},
        "gain_pp": {k: stats(table[k] - table["prior"]) for k in levels[1:4]},
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["princeton", "nist", "data", "scores"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    assert hashlib.sha256(args.princeton.read_bytes()).hexdigest() == SHA
    assert hashlib.sha256(args.nist.read_bytes()).hexdigest() == NIST_SHA
    with np.load(args.data) as source:
        data = dict(source)
    pred = np.load(args.data.with_suffix(".predictions.npy"))
    weights = json.loads(args.scores.read_text())["any"]["weights"]
    result = run(args.princeton, args.nist, data, pred, weights)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
