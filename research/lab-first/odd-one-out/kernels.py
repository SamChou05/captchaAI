"""Export the pairwise scores needed for the three evaluations."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


def extract(path):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with (
        np.load(Path("vectors/vit", sha + ".npz")) as a,
        np.load(Path("vectors/dino", sha + ".npz")) as d,
    ):
        channels = dict(
            aligned=unit(a["pre"]),
            aligned_dot=a["pre"],
            head=unit(a["triplet"]),
            middle=unit(a["middle"]),
            dino=unit(d["cls"]),
            patch=unit(d["patch"]),
        )
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        thumb = (
            np.asarray(
                rgb.resize((16, 16), Image.Resampling.BILINEAR), np.float32
            ).flatten()
            / 255
            - 0.5
        )
        h, s, v = np.array(rgb.resize((64, 64)).convert("HSV")).reshape(-1, 3).T
        bins = (h // 32) * 16 + (s // 64) * 4 + v // 64
        channels["color"] = unit(
            np.sqrt(np.bincount(bins, minlength=128)).astype(np.float32)
        )
        channels["spatial"] = unit(thumb)
    return channels


def index():
    rows = json.load(open("roster.json"))
    classes = json.load(open("test_classes.json"))
    pairs = np.load("judgments.npz")["pairs"]
    names = sorted(p.name for p in Path("photos").iterdir())
    pos = {f: i for i, f in enumerate(names)}
    triplet = np.array([[pos[x] for x in row["files"]] for row in rows])
    rated = np.array([[pos[x] for x in pair] for pair in pairs])
    support = defaultdict(list)
    for row in rows:
        if row["kind"] == "within_class" and row["arm"] == "test":
            support[row["files"][0][:9]].extend(pos[f] for f in row["files"])
    rng = np.random.default_rng(301)
    refs = np.stack([rng.permutation(support[k]) for k in classes])
    ood = np.array([[pos[f"R_{k}_{i}.jpg"] for i in range(8)] for k in classes])
    assert refs.shape == (40, 12) and ood.shape == (40, 8)
    assert (
        len(set(triplet.flat) | set(ood.flat) | set(rated.flat)) == len(names) == 2256
    )
    return names, triplet, rated, refs.ravel(), ood.ravel()


def main():
    extra = not Path("test_classes.json").exists()
    if extra:
        rows = json.load(open("roster.json"))
        names = [f for r in rows for f in r["files"]]
        t = np.arange(len(names)).reshape(-1, 3)
    else:
        names, t, p, refs, ood = index()
    features = [extract(Path("photos", f)) for f in names]
    all_scores = defaultdict(list)
    for name in features[0]:
        x = np.stack([r[name] for r in features])
        a = x[t]
        trip = np.stack(
            [(a[:, (i + 1) % 3] * a[:, (i + 2) % 3]).sum(axis=-1) for i in range(3)],
            axis=1,
        )
        all_scores["levels"].append(trip)
        if extra:
            continue
        all_scores["ratings"].append((x[p[:, 0]] * x[p[:, 1]]).sum(axis=1))
        all_scores["real"].append((x[refs] @ x[refs].T).astype(np.float16))
        all_scores["rendition"].append((x[ood] @ x[refs].T).astype(np.float16))
    np.savez_compressed(
        "kernels.npz",
        channels=np.array(list(features[0])),
        **{k: np.stack(v, axis=-1) for k, v in all_scores.items()},
    )


if __name__ == "__main__":
    main()
