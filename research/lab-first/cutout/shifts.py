"""Replay a change of device or cue on the same objects in the RClicks collection."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist


def groups(path, cue=False):
    points = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["click_type"] != "first":
                continue
            mode = r["dataset"] if cue else r["device"]
            if cue and mode not in ("Text_Description", "Object_CutOut"):
                continue
            family = "TETRIS" if cue else r["dataset"]
            item = (family, r["image_stem"], r["full_stem"])
            if cue:
                # Keep the same device on both sides of a cue comparison.
                item += (r["device"],)
            size = np.hypot(float(r["w"]), float(r["h"]))
            point = (100 * float(r["x"]) / size, 100 * float(r["y"]) / size)
            points[item][mode].append(point)
    return points


def distances(path, cue):
    first, second = ("Object_CutOut", "Text_Description") if cue else ("pc", "mobile")
    names = []
    metrics = []
    for name, v in sorted(groups(path, cue).items()):
        a = v[first]
        b = v[second]
        if min(len(a), len(b)) < 2:
            continue
        names.append(name[:2])
        metrics.append(
            [len(a), len(b), pdist(a).mean(), pdist(b).mean(), cdist(a, b).mean()]
        )
    return names, np.array(metrics)


def split(names):
    images, index = np.unique(names, axis=0, return_inverse=True)
    fold = np.arange(len(images)) % 5
    np.random.default_rng(8415).shuffle(fold)
    return fold[index], index


def ci(values, index):
    totals = np.bincount(index, weights=values)
    count = np.bincount(index)
    rng = np.random.default_rng(1654)
    draws = []
    for _ in range(20):
        ids = rng.integers(len(count), size=(100, len(count)))
        draws.extend(totals[ids].sum(1) / count[ids].sum(1))
    return [float(np.mean(values)), *np.percentile(draws, [2.5, 97.5])]


def forecast(names, metrics, m, k):
    """Energy score of a mixture of an old and a new empirical click distribution."""
    na, nb, aa, bb, ab = metrics.T
    # m=-1 uses all archived source clicks. Otherwise require m+k to compare
    # spending the same extra click budget within the source condition.
    mask = (nb >= k + 1) & (na >= m + k if m != -1 else na > 1)
    names = names[mask]
    fold, image = split(names)
    na, nb, aa, bb, ab = metrics[mask].T
    used = na if m == -1 else m
    # Mean energy score at a held-out target click, integrated over every
    # permissible sample (target clicks drawn without replacement).
    oracle = bb / 2
    old = ab - (1 - 1 / used) * aa / 2
    delta = old - oracle
    mix = np.zeros(len(names))
    for i in range(5):
        excess = max(0.0, delta[fold != i].mean())
        weight = excess / (excess + oracle[fold != i].mean() / k)
        mix[fold == i] = weight
    updated = oracle + (1 - mix) ** 2 * delta + mix**2 * oracle / k
    result = {
        "images": int(image.max() + 1),
        "groups": len(image),
        "source_taps_median": float(np.median(na)),
        "new_taps_median": float(np.median(nb)),
        "weight": mix.mean(),
        "old": old.mean(),
        "updated": updated.mean(),
        "reduction": ci(old - updated, image),
    }
    if m != -1:
        source_only = ab - (1 - 1 / (m + k)) * aa / 2
        result["matched_old"] = source_only.mean()
        result["vs_matched"] = ci(source_only - updated, image)
    return result


def analyze(names, metrics):
    return {
        f"{m} then {k}": forecast(np.array(names), metrics, m, k)
        for m in [3, -1]
        for k in [1, 3, 10]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    data = {}
    for name, filename, cue in [
        ("mobile", "clicks.csv", False),
        ("text", "previews.csv", True),
    ]:
        data[name] = analyze(*distances(args.dataset / filename, cue))
    print(json.dumps(data, indent=2))
