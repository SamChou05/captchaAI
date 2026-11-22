"""Compress public specialist outputs to pre-specified label-free features."""

import numpy as np

from common import ROOT
from data import load


def main():
    d = load()
    old = np.load(ROOT / "embeddings.npz")
    by = {k: i for i, k in enumerate(old["sample_id"])}
    idx = [by[k] for k in d["sample"]]
    assert np.array_equal(old["covered"][idx], d["covered"])
    im = old["image_embedding"][idx]
    proto = old["nearest_prototype_embedding"][idx]
    target = old["target_embedding"][idx]
    dist = np.sort(np.nan_to_num(1 - old["prototype_similarities"][idx]), axis=1)
    delta = np.nan_to_num(im - proto)
    cos = np.einsum("ij,ij->i", im, target)
    # Extra signals beyond the closest-prototype score.
    extra = np.column_stack(
        [
            np.log1p(50 * dist[:, 1]),
            np.log1p(50 * dist[:, 4]),
            np.log1p(50 * dist[:, 9]),
            np.log1p(50 * (dist[:, 1] - dist[:, 0])),
            np.log1p(50 * np.std(dist, axis=1)),
            cos,
        ]
    )
    proj = (
        np.random.default_rng(60821).normal(size=(im.shape[1], 24)).astype(np.float32)
    )
    feats = np.column_stack([extra, im @ proj, delta @ proj])
    assert np.isfinite(feats).all()
    np.savez_compressed("richer.npz", x=feats.astype("float16"), sample=d["sample"])


def enrich(d):
    s = np.load("richer.npz")
    assert np.array_equal(s["sample"], d["sample"])
    x = s["x"].astype(float)
    y = x[d["starts"], :6]
    return y, x


if __name__ == "__main__":
    main()
