"""Measure how few consensus action preferences affect reranking on new scenes."""

import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 100
BUDGETS = (16, 64, 256)


def label_scores(path, ids):
    with path.open() as stream:
        labels = {r["pair_id"]: r["action"] for r in map(json.loads, stream)}
    return np.array([{"left": 1, "right": -1, "tie": 0}[labels[k]] for k in ids])


def diff(a):
    return a[:, 0] - a[:, 1]


def feature_sets(d, slots=23):
    actions = d["actions"][:, :, :slots]
    probs = d["probs"][:, :, :slots].astype(float)
    attrs = np.concatenate([d["x"], d["align"]], axis=-1)[:, :, :slots].astype(float)
    names = list(d["names"])
    p = np.take_along_axis(probs, actions[..., None], axis=-1)[..., 0]
    shifted = np.roll(actions, max(1, slots // 2), axis=2)
    wrong = np.take_along_axis(probs, shifted[..., None], axis=-1)[..., 0]
    feat = {
        "prob": p.mean(-1),
        "logp": np.log(p.clip(1e-4)).mean(-1),
        "agreement": (probs.argmax(-1) == actions).mean(-1),
        "brier": (2 * p - (probs**2).sum(-1)).mean(-1),
        "blind_peak": probs.max(-1).mean(-1),
        "timeline": (p - wrong).mean(-1),
    }
    raw = [
        "speed",
        "intensity_change",
        "field_cosine",
        "field_projection",
        "positive_fraction",
        "field_relative_residual",
    ]
    for name in raw:
        feat[name] = attrs[..., names.index(name)].mean(-1)
    feat["neg_residual"] = -feat.pop("field_relative_residual")
    primary = np.stack(list(feat.values()), -1)
    # Retain all motion features in the larger variant.
    visual = np.concatenate([primary[:, :, :6], attrs.mean(2), attrs.std(2)], axis=-1)
    models = np.unique(d["models"])
    identity = (d["models"][..., None] == models).astype(float)
    sets = {
        "id": identity,
        "summary": primary,
        "visual": visual,
        "compact": np.concatenate([primary, identity], -1),
        "full": np.concatenate([visual, identity], -1),
    }
    return {k: diff(x) for k, x in sets.items()}, {k: diff(x) for k, x in feat.items()}


def ridge(train, labels, test, penalty=10):
    scale = np.sqrt((train**2).mean(axis=0)).clip(1e-6)
    x = train / scale
    w = np.linalg.solve(x.T @ x + penalty * np.eye(len(scale)), x.T @ labels)
    return (test / scale) @ w


def auto_rules(d, sets, feat):
    train = d["split"] == "train"
    for outcome in ("logp", "prob", "field_cosine"):
        score = feat[outcome]
        pred = ridge(sets["id"][train], score[train], sets["id"])
        feat["gen_" + outcome] = pred
        feat["mixed_" + outcome] = (pred + score) * 0.5
    return feat


def permute(y, models, rng):
    # Permute signed outcomes within each unordered generator pair.
    sort = np.sort(models, axis=1)
    signs = np.where(models[:, 0] == sort[:, 0], 1, -1)
    oriented = signs * y
    for group in np.unique(sort, axis=0):
        ii = np.where(np.all(sort == group, axis=1))[0]
        oriented[ii] = rng.permutation(oriented[ii])
    return oriented * signs


def predict(d, y, subset, slots, teacher, configuration="all"):
    target = d["split"] == subset
    train = np.where(d["split"] == "train")[0]
    sets, feat = feature_sets(d, slots)
    feat = auto_rules(d, sets, feat)
    # Multiple synthetic recipes can be compared on development scenes.
    pred = {f"auto_{k}": v[target][None, :] for k, v in feat.items()}
    if configuration != "all":
        sets = {k: v for k, v in sets.items() if k in {"id", "summary", configuration}}
    rng = np.random.default_rng(725)
    for _ in range(DRAWS):
        order = rng.permutation(train)
        perm = y.copy()
        perm[train] = permute(y[train], d["models"][train], rng)
        for budget in BUDGETS:
            idx = order[:budget]
            votes = np.column_stack([y[idx], np.sign(feat[teacher][idx]), perm[idx]])
            for name, x in sets.items():
                score = ridge(x[idx], votes, x[target])
                for v, key in enumerate(["human", "synthetic", "shuffle"]):
                    pred.setdefault(f"{key}_{name}_{budget}", []).append(score[:, v])
    return {k: np.asarray(v) for k, v in pred.items()}


def correct(scores, y):
    # Half credit for a predicted tie on a decisive pair.
    return (np.sign(scores) * y + 1) / 2


def report(d, label, subset, slots, teacher, configuration, output):
    pred = predict(d, label, subset, slots, teacher, configuration)
    target = d["split"] == subset
    y = label[target]
    table = {}
    for k, v in pred.items():
        acc = correct(v[:, y != 0], y[y != 0]).mean(-1)
        table[k] = {
            "decisive": round(100 * acc.mean(), 4),
            "primary_sd": round(100 * acc.std(), 3),
            "threeway": round(100 * (np.sign(v) == y).mean(), 4),
        }
    np.savez_compressed(
        output,
        ids=d["ids"][target],
        models=d["models"][target],
        y=y,
        groups=d["groups"][target],
        families=d["families"][target],
        **pred,
    )
    return {"n": len(y), "nties": int((y == 0).sum()), "scores": table}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("subset", choices=["dev", "test"])
    p.add_argument("output", type=Path)
    p.add_argument("--teacher", default="prob")
    p.add_argument("--configuration", default="compact")
    p.add_argument("--slots", type=int, default=23)
    args = p.parse_args()
    data = dict(np.load(args.features))
    y = label_scores(args.labels, data["ids"])
    r = report(
        data, y, args.subset, args.slots, args.teacher, args.configuration, args.output
    )
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
