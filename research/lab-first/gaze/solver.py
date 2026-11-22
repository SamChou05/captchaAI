"""Fit a gaze-target classifier using only intended object labels on other setups."""

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve

sys.path.insert(0, str(Path(__file__).resolve().parent))


def folds(d):
    actor = np.array([m["Actor"] for m in d["meta"]])
    fold = np.full(len(actor), -1)
    rng = np.random.default_rng(28513)
    for who in np.unique(actor):
        keys = np.unique(d["setups"][actor == who])
        for i, k in enumerate(rng.permutation(keys)):
            fold[d["setups"] == k] = i % 3
    return fold


def sim(x, normalize=False):
    x = np.nan_to_num(x.astype("float32"))
    if normalize:
        x = x / x.std(axis=0).clip(0.01)
    norm = (x * x).sum(1)
    dist = (norm[:, None] + norm[None, :] - 2 * x @ x.T).clip(0)
    bandwidth = max(np.median(dist), 1e-6)
    return np.exp(-dist / bandwidth)


def descriptors(d):
    n = len(d["ids"])
    mask = d["mask"]
    xy = d["xy"]
    box = d["faces"]
    c = (box[:, :2] + box[:, 2:]) / 2
    i, j = np.where(mask)
    a = xy[i, j]
    v = a - c[i]
    angle = np.arctan2(v[:, 0], v[:, 1])
    geom = np.column_stack([a, v, angle])
    opts = {}
    model = d["models"]
    gll = model["gazelle_dinov2_vitl14"]
    opts["specialist"] = gll[i, j]
    specialist = [v for k, v in model.items() if "gazelle" in k]
    opts["lle_votes"] = np.mean(specialist, axis=0)[i, j]
    opts["moon"] = model["moondream"][i, j]
    opts["reasoning"] = model["o1-2024-12-17"][i, j]
    opts["vlm3"] = np.mean(
        [model[k] for k in ["gpt-4o", "gemini-1.5-pro", "Qwen2.5-VL-72B-Instruct"]],
        axis=0,
    )[i, j]
    opts["allvlm"] = np.mean(
        [v for k, v in model.items() if "gazelle" not in k and k != "moondream"], axis=0
    )[i, j]
    aux = np.column_stack(list(opts.values()))
    feature = np.column_stack([geom, aux])
    with np.load(Path(__file__).with_name("descriptors.npz")) as z:
        assert np.array_equal(z["ids"], d["ids"])
        eye, heat, u = z["eye"], z["heat"], z["uni"]
    feature = np.column_stack([feature, heat])
    images = (sim(eye[:, :9], True) + sim(eye[:, 9:], True)) / 2
    azimuth = []
    for pitch, yaw in (u[:, :2].T, u[:, 2:4].T):
        azimuth.append(np.arctan2(-np.sin(yaw) * np.cos(pitch), -np.sin(pitch)))
    direct = np.stack(azimuth, axis=-1)
    alignment = direct[i] - angle[:, None]
    feature = np.column_stack([feature, alignment, np.abs(alignment)])
    images = (images + 2 * sim(u, True)) / 3
    g = sim(geom, True)
    k = images[i[:, None], i[None, :]] * (0.7 * g + 0.3 * g**3) + 0.25 * sim(
        feature, True
    )
    # Data for the subsequent clarity model, where the lab knows the target.
    label = d["labels"]
    hit = label[i] == j
    assert hit.sum() == n
    dist = np.sqrt(((xy - xy[np.arange(n), label, None, :]) ** 2).sum(-1))
    dist[(~mask) | (dist == 0)] = 9
    camera = np.array(
        [
            [
                int(m["n_candidates"]),
                int(m["Proximity"]),
                int(m["Angle"] == "front"),
                int(m["Angle"] == "right"),
            ]
            for m in d["meta"]
        ]
    )
    control = np.column_stack([camera, dist.min(1), feature[hit]])
    return k, i, j, control


def all_scores(d, k, i, j, splits):
    n = len(d["ids"])
    label = d["labels"]
    y = (label[i] == j).astype("float32") - 1 / d["mask"][i].sum(1)
    pred = []
    for select in splits:
        keep = select[i]
        train = k[keep][:, keep].astype("float64")
        train.flat[:: len(train) + 1] += 0.06
        w = solve(train, y[keep], assume_a="pos")
        out = np.full((n, 4), -5.0)
        out[i[~keep], j[~keep]] = k[~keep][:, keep] @ w
        pred.append(out)
    return np.stack(pred)


def predictions(d):
    k, i, j, control = descriptors(d)
    fold = folds(d)
    actor = np.array([m["Actor"] == "Y" for m in d["meta"]])
    splits = (
        [fold != f for f in range(3)] + [fold == f for f in range(3)] + [~actor, actor]
    )
    results = all_scores(d, k, i, j, splits)
    return fold, actor, control.astype("float32"), results.astype("float32")
