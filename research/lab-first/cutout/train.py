"""Select a SAM candidate mask using human or simulated points as training prompts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(files):
    keep = ["dataset", "full_stem", "source", "scores", "iou", "single_iou", "features"]
    arrays = defaultdict(list)
    feature_names = None
    for path in files:
        with np.load(path) as data:
            if feature_names is not None:
                assert np.array_equal(data["feature_names"], feature_names)
            feature_names = data["feature_names"]
            for name in keep:
                arrays[name].append(data[name])
    out = {k: np.concatenate(vals) for k, vals in arrays.items()}
    for name in ("scores", "iou", "single_iou", "features"):
        assert np.isfinite(out[name]).all(), name
        out[name] = out[name].astype(float)
    out["area"] = out["features"][:, :, list(feature_names).index("area_fraction")]
    return out


def identity(d, keys, sequences=None):
    with keys.open() as f:
        mapping = {
            (r["dataset"], r["full_stem"]): r["source_hash"] for r in csv.DictReader(f)
        }
    if sequences:
        with sequences.open() as f:
            for r in csv.DictReader(f):
                mapping["DAVIS", r["full_stem"]] = "video:" + r["sequence"]
    ids = list(zip(d["dataset"], d["full_stem"]))
    _, obj = np.unique(ids, axis=0, return_inverse=True)
    _, group = np.unique([mapping[k] for k in ids], return_inverse=True)
    return obj, group


def fit(x, y, indices):
    # Each selected image contributes the same number of queried points.
    # Fit relative IoUs since only score differences affect mask selection.
    features = x[indices].reshape(-1, x.shape[-1])
    labels = y[indices].ravel()
    rms = np.sqrt((features**2).mean(axis=0))
    scale = np.where(rms > 1e-7, rms, 1)
    scaled = features / scale
    cov = scaled.T @ scaled / len(labels)
    target = scaled.T @ labels / len(labels)
    return np.linalg.solve(cov + 0.1 * np.eye(len(cov)), target) / scale


def group_average(v, obj, group):
    # Average taps in each object, then objects in each distinct source image.
    _, first, idx = np.unique(obj, return_index=True, return_inverse=True)
    per_object = np.bincount(idx, weights=v) / np.bincount(idx)
    _, groups = np.unique(group[first], return_inverse=True)
    return np.bincount(groups, weights=per_object) / np.bincount(groups)


def ci(vals):
    ids = np.random.default_rng(21359).integers(len(vals), size=(4000, len(vals)))
    return [float(vals.mean()), *np.percentile(vals[ids].mean(axis=1), [2.5, 97.5])]


def compare(d, keys, budget, reps, sequences=None):
    obj, group = identity(d, keys, sequences)
    photos = np.unique(group)
    fold = np.arange(len(photos)) % 5
    np.random.default_rng(85237).shuffle(fold)
    x = d["features"]
    assert x.shape[:2] == d["iou"].shape
    x = x - x.mean(axis=1, keepdims=True)
    y = d["iou"] - d["iou"].mean(axis=1, keepdims=True)
    source = d["source"].astype("U16")
    actual = np.isin(source, ["pc", "mobile"])
    source[actual] = "human"
    folds = range(5)
    if sequences:
        held_out = d["dataset"] == "DAVIS"
        assert held_out.any()
        fold[:] = 1
        fold[group[held_out]] = 0
        folds = [0]
        actual &= held_out
    names = np.unique(source)
    rows = defaultdict(list)
    for i, (condition, label) in enumerate(zip(source, obj)):
        rows[condition, label].append(i)
    scenes = {p: np.unique(obj[group == p]) for p in photos}
    schemes = {n: (n, 1) for n in names}
    schemes["human3"] = ("human", 3)
    for name in ("uniform", "learned"):
        if name in names:
            schemes[name + "32"] = (name, 32)
    predictions = {key: np.full((reps, actual.sum()), np.nan) for key in schemes}
    for fold_id in folds:
        order = np.random.default_rng(9638 + fold_id)
        source_rng = {n: np.random.default_rng(5231 + fold_id) for n in schemes}
        training = photos[fold != fold_id]
        test = np.where(actual & (fold[group] == fold_id))[0]
        idx = np.where(fold[group[actual]] == fold_id)[0]
        assert len(training) >= budget
        for rep in range(reps):
            chosen = order.choice(training, budget, replace=False)
            objects = [order.choice(scenes[p]) for p in chosen]
            for name, (condition, n) in schemes.items():
                draws = source_rng[name]
                points = np.concatenate(
                    [
                        draws.choice(rows[condition, o], n, replace=False)
                        for o in objects
                    ]
                )
                assert not np.isin(group[points], group[test]).any()
                coef = fit(x, y, points)
                pred = (x[test] @ coef).argmax(axis=1)
                predictions[name][rep, idx] = d["iou"][test, pred]
    for r in predictions.values():
        assert np.isfinite(r).all()
    defaults = d["scores"].argmax(axis=1)
    v = d["iou"][np.arange(len(defaults)), defaults]
    predictions["default"] = v[actual][None, :]
    predictions["single"] = d["single_iou"][actual][None, :]
    iou = d["iou"][actual]
    predictions["largest"] = iou[np.arange(len(iou)), d["area"][actual].argmax(axis=1)][
        None, :
    ]
    predictions["oracle"] = d["iou"][actual].max(axis=1)[None, :]
    scores = {
        n: group_average(v.mean(0), obj[actual], group[actual])
        for n, v in predictions.items()
    }
    bad = {
        n: group_average((v < 0.5).mean(0), obj[actual], group[actual]).mean()
        for n, v in predictions.items()
    }
    return {
        "test_groups": len(np.unique(group[actual])),
        "objects": len(np.unique(obj[actual])),
        "clicks": int(actual.sum()),
        "budget": budget,
        "reps": reps,
        "ious": {n: float(z.mean()) for n, z in scores.items()},
        "failures_below_50": bad,
        "human_minus": {
            n: ci(scores["human"] - z) for n, z in scores.items() if n != "human"
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--keys", type=Path, default=Path(__file__).with_name("sources.csv")
    )
    parser.add_argument("--images", type=int, default=64)
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument(
        "--sequences",
        type=Path,
        help="evaluate exclusively on DAVIS, clustered by source video",
    )
    opt = parser.parse_args()
    print(
        json.dumps(
            compare(load(opt.files), opt.keys, opt.images, opt.reps, opt.sequences),
            indent=2,
        )
    )
