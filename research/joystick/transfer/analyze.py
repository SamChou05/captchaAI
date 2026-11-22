"""Cross-dataset transfer of human camera-preference labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from ranking.rank import ridge
from sklearn.ensemble import ExtraTreesClassifier

from .data import load

DRAWS = 200
BOOT = 5000


def train(data, mask):
    valid = (data["commands"] >= 0) & mask[:, None]
    x = data["attrs"][:, :, :46][valid]
    y = data["commands"][valid]
    model = ExtraTreesClassifier(
        n_estimators=80,
        max_features=0.8,
        max_depth=14,
        min_samples_leaf=10,
        n_jobs=3,
        random_state=668,
    )
    model.fit(x, y)
    assert np.array_equal(model.classes_, np.arange(8))
    return model


def predict(model, x):
    n, t, _ = x.shape
    return model.predict_proba(x[:, :, :46].reshape(-1, 46)).reshape(n, t, 8)


def inverse_models(datasets):
    probs = {}
    for source, target in (("wr", "ra"), ("ra", "wr")):
        data = datasets[source]
        other = datasets[target]
        own = np.zeros((*data["commands"].shape, 8), np.float32)
        for fold in range(5):
            test = data["fold"] == fold
            model = train(data, ~test)
            own[test] = predict(model, data["attrs"][test])
        model = train(data, data["fold"] >= 0)
        cross = predict(model, other["attrs"]).astype(np.float32)
        probs[source] = {source: own, target: cross}
    return probs


def features(data, probs, window=4):
    attrs = data["attrs"][:, :window].astype(float)
    actions = data["commands"][:, :window]
    probs = probs[:, :window].astype(float)
    p = np.take_along_axis(probs, actions[..., None], axis=-1)[..., 0]
    # For auxiliary full-clip teachers, retain slots in the eight shared commands.
    valid = actions >= 0

    def mean(v):
        return (v * valid).sum(-1) / valid.sum(-1).clip(1)

    feat = {
        "prob": mean(p),
        "logp": mean(np.log(np.maximum(p, 1e-4))),
        "agreement": mean(probs.argmax(-1) == actions),
        "brier": mean(2 * p - (probs**2).sum(-1)),
        "peak": mean(probs.max(-1)),
    }
    for k in (
        "speed",
        "intensity_change",
        "field_cosine",
        "field_projection",
        "positive_fraction",
        "field_relative_residual",
    ):
        feat[k] = mean(attrs[..., data["names"].index(k)])
    feat["neg_residual"] = -feat.pop("field_relative_residual")
    a, b = data["index"].T
    return {k: v[a] - v[b] for k, v in feat.items()}


def human(data, idx, rng):
    v = data["y"][idx]
    if data["name"] == "ra":
        # Exact distribution of one random observed ballot on each sampled pair.
        return np.where(rng.random(len(idx)) < (1 + v) / 2, 1, -1)
    return v


def fit(source, target, probs):
    s = source["name"]
    t = target["name"]
    inv = probs[s]
    own = probs[t]
    source_features = features(source, inv[s])
    target_features = features(target, inv[t])
    auto_source = features(source, inv[s], None)["prob"]
    auto_target = features(target, inv[t], None)["prob"]
    by_target = features(target, own[t])
    x = np.stack(list(source_features.values()), axis=1)
    z = np.stack(list(target_features.values()), axis=1)
    local = np.stack(list(by_target.values()), axis=1)
    pred = {f"direct_{k}": v for k, v in target_features.items()}
    pred.update({f"target_{k}": v for k, v in by_target.items()})
    pred["full_prob"] = auto_target
    pred["target_full_prob"] = features(target, own[t], None)["prob"]

    if s == "wr":
        ii = np.flatnonzero(np.isfinite(source["vlm"]))
        assert len(ii) == 46
        for k, y in (
            ("human", source["y"]),
            ("vlm", source["vlm"]),
            ("synthetic", np.sign(auto_source)),
        ):
            pred[f"matched46_{k}"] = ridge(x[ii], y[ii], z)
    pred = {k: np.sign(v[None, :]) for k, v in pred.items()}
    rng = np.random.default_rng(45108)

    def record(key, score):
        if key not in pred:
            pred[key] = np.empty((DRAWS, len(z)), np.int8)
        pred[key][draw] = np.sign(score)

    for draw in range(DRAWS):
        idx = rng.choice(len(x), 64, replace=False)
        votes = human(source, idx, rng)
        y = np.column_stack(
            [
                votes,
                np.sign(source_features["prob"][idx]),
                np.sign(auto_source[idx]),
                np.sign(source["y"][idx]),
            ]
        )
        for n in (16, 64):
            out = ridge(x[idx[:n]], y[:n], z)
            for j, label in enumerate(
                ("human", "synthetic", "full_synthetic", "majority")
            ):
                record(f"{label}{n}", out[:, j])
        record("local_inverse_human64", ridge(x[idx], votes, local))
        extra = np.zeros((len(z), 4))
        for fold in range(5):
            test = target["pair_folds"] == fold
            j = rng.choice(np.flatnonzero(~test), 64, replace=False)
            assert not set(target["pair_groups"][test]) & set(target["pair_groups"][j])
            h = human(target, j, rng)
            tlabels = np.column_stack(
                [h, np.sign(target_features["prob"][j]), np.sign(auto_target[j])]
            )
            sy = np.repeat(votes[:, None], 3, axis=1)
            extra[test, :3] = ridge(
                np.vstack([x[idx], z[j]]), np.vstack([sy, tlabels]), z[test]
            )
            extra[test, 3] = ridge(z[j], h, z[test])
        for i, k in enumerate(
            ("add_human", "add_synthetic", "add_full_synthetic", "local_human64")
        ):
            record(k, extra[:, i])
    return pred


def summarize(pred, target):
    y = target["y"]
    groups = target["pair_groups"]
    valid = y != 0 if target["name"] == "wr" else np.ones(len(y), bool)
    _, gid = np.unique(groups[valid], return_inverse=True)
    ng = gid.max() + 1
    bootstrap = np.random.default_rng(3690).multinomial(
        ng, np.full(ng, 1 / ng), size=BOOT
    )
    counts = np.bincount(gid)
    nn = bootstrap @ counts

    def report(v):
        perpair = v.mean(axis=0)
        sums = np.bincount(gid, weights=perpair[valid])
        interval = np.percentile((bootstrap @ sums) / nn, [2.5, 97.5])
        return {
            "mean": float(perpair[valid].mean()),
            "ci95": interval.tolist(),
            "sd_draw": float(v[:, valid].mean(1).std()),
            "novel_generator_mean": float(perpair[target["unseen"] & valid].mean()),
            "vote_weighted": float(
                np.average(perpair[valid], weights=target["counts"][valid])
            ),
        }

    scores = {}
    for k, p in pred.items():
        scores[k] = report((1 + p * y) / 2)
        scores[k]["majority"] = float(
            (1 + p.mean(0)[y != 0] * np.sign(y[y != 0])).mean() / 2
        )
    contrasts = {}
    for key, refs in [
        (
            "human64",
            (
                "direct_prob",
                "target_prob",
                "synthetic64",
                "full_synthetic64",
                "direct_field_cosine",
                "direct_field_projection",
            ),
        ),
        (
            "add_human",
            (
                "human64",
                "add_synthetic",
                "add_full_synthetic",
                "target_prob",
                "direct_prob",
                "local_human64",
            ),
        ),
        ("local_inverse_human64", ("target_prob",)),
        ("matched46_human", ("matched46_vlm", "matched46_synthetic")),
    ]:
        if key in pred:
            for ref in refs:
                contrasts[f"{key} - {ref}"] = report((pred[key] - pred[ref]) * y / 2)
    return {
        "n_pairs": len(y),
        "n_eval": int(valid.sum()),
        "n_groups": int(ng),
        "n_ties": int((y == 0).sum()),
        "n_novel": int((valid & target["unseen"]).sum()),
        "scores": scores,
        "contrasts": contrasts,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Prepared WorldReward cache")
    cli.add_argument("flow", type=Path, help="WorldReward flow features")
    cli.add_argument(
        "ranking", type=Path, help="Rapidata folder with clips.json and pairs.json"
    )
    cli.add_argument("rapid_features", type=Path, help="Output of transfer.extract")
    args = cli.parse_args()
    d = load(args.source, args.flow, args.ranking, args.rapid_features)
    probs = inverse_models(d)
    report = {}
    for s, t in (("wr", "ra"), ("ra", "wr")):
        predictions = fit(d[s], d[t], probs)
        report[f"{s}_to_{t}"] = summarize(predictions, d[t])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
