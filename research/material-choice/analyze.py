"""Measure transfer to held-out materials, using study.npz from prepare.py."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve

FEATURES = ("dino", "clip", "resnet", "color", "siglip2", "texture")
SEEDS = range(909, 914)
BUDGETS = (32, 128, 512, 2048, 8192)
DIM = 24
REPEATS = 3
ROW, COL = np.triu_indices(DIM)
SCALE = np.where(ROW == COL, 1, np.sqrt(2))


def feature_subsets(features):
    return {
        "+".join(features[i] for i in inds): list(inds)
        for size in range(1, len(features) + 1)
        for inds in combinations(range(len(features)), size)
    }


SUBSETS = feature_subsets(FEATURES)


def load_study(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory / "study.npz"
    with np.load(path, allow_pickle=False) as source:
        return dict(source)


def kernels(study, dataset, features=FEATURES):
    return np.stack(
        [study[f"{dataset}_{name.removeprefix('center_')}"] for name in features]
    )


def unambiguous(rows):
    # chrome-steel.jpg and chrome.jpg exchange indices when sorting stems.
    return rows[~np.isin(rows[:, :3], [17, 18]).any(axis=1)]


def expand_votes(rows):
    triples = rows[:, :3]
    return np.concatenate(
        [
            np.repeat(triples, rows[:, 3], axis=0),
            np.repeat(triples[:, [0, 2, 1]], rows[:, 4], axis=0),
        ]
    )


def centered_cosine(raw, train):
    """Subtract the training mean from unit vectors, then normalize, in kernel space."""
    mean = raw[:, :, train].mean(axis=2)
    offset = mean[:, train].mean(axis=1)
    centered = raw - mean[:, :, None] - mean[:, None, :] + offset[:, None, None]
    norm = np.sqrt(np.maximum(np.diagonal(centered, axis1=1, axis2=2), 1e-12))
    return centered / norm[:, :, None] / norm[:, None, :]


def representation(raw, train, features=FEATURES):
    """Scale cosine kernels and fit pooled PCA using only training images."""
    center = [key.startswith("center_") for key in features]
    if any(center):
        raw = raw.copy()
        raw[center] = centered_cosine(raw[center], train)
    idx = np.flatnonzero(train)
    off_diag = ~np.eye(len(idx), dtype=bool)
    sd = raw[:, train][:, :, train][:, off_diag].std(axis=1)
    scaled = raw / sd[:, None, None]
    neural = scaled[[k.removeprefix("center_") != "color" for k in features]].mean(
        axis=0
    )
    mean = neural[:, idx].mean(axis=1)
    centered = neural - mean[None, :] - mean[:, None] + mean[idx].mean()
    eig, vec = eigh(
        centered[np.ix_(idx, idx)], subset_by_index=[len(idx) - DIM, len(idx) - 1]
    )
    z = (centered[:, idx] @ vec) / np.sqrt(np.maximum(eig, 1e-12))
    z /= np.sqrt(np.square(z[idx]).sum(axis=1).mean())
    return scaled, z


def design(k, z, triples):
    ref, pos, neg = triples.T
    a = z[ref]
    b = z[pos] - z[neg]
    products = (a[:, :, None] * b[:, None, :] + a[:, None, :] * b[:, :, None]) / 2
    sym = products[:, ROW, COL] * SCALE
    return np.column_stack([(k[:, ref, pos] - k[:, ref, neg]).T, sym])


def predict(x, k, z, triples, target=None):
    # Ridge score: global kernel mixture plus a symmetric bilinear term on PCA
    # features. Preferred-minus-other rows have target +1 and no intercept.
    cov = x.T @ x
    cov.flat[:: len(cov) + 1] += 10
    rhs = x.sum(axis=0) if target is None else x.T @ target
    coef = solve(cov, rhs, assume_a="pos")
    similarity = np.einsum("k,kij->ij", coef[: len(k)], k)
    if len(coef) > len(k):
        metric = np.zeros((DIM, DIM))
        metric[ROW, COL] = coef[len(k) :] / SCALE
        metric[COL, ROW] = metric[ROW, COL]
        similarity += z @ metric @ z.T
    ref, pos, neg = triples.T
    return similarity[ref, pos] - similarity[ref, neg]


def credit(margin):
    return (np.sign(margin) + 1) * 0.5


def learning_predictions(k, z, held, train, test, coarse, classes, rng):
    local = (np.cumsum(held) - 1)[test]
    k_test, z_test = k[:, held][:, :, held], z[held]

    def evaluate(x, target=None):
        return predict(x, k_test, z_test, local, target)

    for _ in range(REPEATS):
        rows = rng.choice(len(train), max(BUDGETS), replace=False)
        x = design(k, z, train[rows])
        for size in BUDGETS:
            yield f"metric{size}", evaluate(x[:size])
        yield "blend2048", evaluate(x[:2048, : len(k)])
        yield "random512", evaluate(x[:512], rng.choice([-1.0, 1.0], 512))
        if len(coarse):
            sample = coarse[rng.choice(len(coarse), 2048, replace=False)]
            x = design(k, z, sample)
            same = classes[sample[:, 0]] == classes[sample[:, 1]]
            yield "coarse_human2048", evaluate(x)
            yield "coarse_auto2048", evaluate(x, np.where(same, 1.0, -1.0))


def partition(
    raw, classes, triples, seed, photos, *, features=FEATURES, subsets=SUBSETS
):
    n = classes.max() + 1
    folds = 4 if photos else 3
    rng = np.random.default_rng(seed)
    fold = np.empty(n, dtype=int)
    fold[rng.permutation(n)] = np.arange(n) % folds
    labels = classes[triples]
    r, p, q = labels.T
    distinct = (r != p) & (r != q) & (p != q)
    same = (r == p) ^ (r == q)
    membership = fold[labels]
    # Attribute each vote to all three materials to support deleting any
    # material with all of its appearances in the jackknife.
    hits = defaultdict(lambda: np.zeros(n))
    for f in range(folds):
        held = fold[classes] == f
        k, z = representation(raw, ~held, features)
        all_train = (membership != f).all(axis=1)
        train = triples[all_train & distinct]
        coarse = triples[all_train & same] if photos else triples[:0]
        test = triples[(membership == f).all(axis=1) & distinct]
        assert held[test].all() and not held[train].any()
        involved = classes[test].ravel()
        hits["counts"] += np.bincount(involved, minlength=n)
        ref, pos, neg = test.T
        # Score test triples directly to avoid averaging full image matrices for
        # each subset. Only the sign of the combined margin determines credit.
        margins_by_kernel = (k[:, ref, pos] - k[:, ref, neg]).copy()
        for name, inds in subsets.items():
            margins = margins_by_kernel[inds].sum(axis=0)
            hits[name] += np.bincount(
                involved, weights=np.repeat(credit(margins), 3), minlength=n
            )
        predictions = learning_predictions(
            k, z, held, train, test, coarse, classes, rng
        )
        for name, margins in predictions:
            hits[name] += (
                np.bincount(
                    involved, weights=np.repeat(credit(margins), 3), minlength=n
                )
                / REPEATS
            )
    return hits


def summarize(parts, *, features=FEATURES, subsets=SUBSETS):
    sums = {k: sum(d[k] for d in parts) for k in parts[0]}
    counts = sums.pop("counts")
    scores = {k: 100 * v.sum() / counts.sum() for k, v in sums.items()}
    best = max(subsets, key=scores.get)
    active = counts > 0

    def contrast(key):
        delta = sums[key] - sums[best]
        gain = scores[key] - scores[best]
        deletion = (
            100
            * (delta.sum() / 3 - delta[active])
            / (counts.sum() / 3 - counts[active])
        )
        width = 1.96 * deletion.std() * np.sqrt(active.sum() - 1)
        return {
            "gain_pp": gain,
            "conditional_95_pp": [gain - width, gain + width],
            "partition_gains_pp": [
                100 * (d[key] - d[best]).sum() / d["counts"].sum() for d in parts
            ],
        }

    return {
        "materials_tested": int(active.sum()),
        "votes_tested_per_partition": [int(d["counts"].sum() / 3) for d in parts],
        "best_frozen": best,
        "agreement_pct": {
            k: v
            for k, v in scores.items()
            if k in features or k == best or k not in subsets
        },
        "vs_best_frozen": {f"metric{n}": contrast(f"metric{n}") for n in BUDGETS},
    }


def transfer(study, dataset, features=FEATURES, *, seeds=SEEDS, recipe=None):
    photos = dataset == "stuff"
    if photos:
        triples = study["stuff_votes"]
    else:
        triples = np.concatenate(
            [expand_votes(unambiguous(study[split])) for split in ["train", "test"]]
        )
    raw = kernels(study, dataset, features)
    _, classes = np.unique(study[dataset + "_names"], return_inverse=True)
    subsets = (
        feature_subsets(features)
        if recipe is None
        else {"+".join(recipe): [features.index(name) for name in recipe]}
    )
    parts = [
        partition(
            raw, classes, triples, seed, photos, features=features, subsets=subsets
        )
        for seed in seeds
    ]
    return summarize(parts, features=features, subsets=subsets)


def main():
    study = load_study(__doc__)
    output = {"timing": json.loads(str(study["timing"]))}
    for name in ("stuff", "lagunas"):
        output[name] = transfer(study, name)
    ref, pos, neg = study["stuff_names"][study["stuff_votes"]].T
    coarse = (ref == pos) ^ (ref == neg)
    output["coarse"] = {
        "trials": int(coarse.sum()),
        "favored_same_class_pct": 100 * np.mean(ref[coarse] == pos[coarse]),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
