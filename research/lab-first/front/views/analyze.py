"""Measure human agreement with the selected view in each rendered triplet."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

EYE = np.eye(3)
EXPERTS = ["geometry", "unfiltered", "filtered", "score", "vlm"]


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fp:
        return [json.loads(line) for line in fp]


def features(rows):
    g = np.array([r["geometry"] for r in rows], float)
    g = np.delete(g, 6, axis=2)  # Mutual information missing in the train/valid release.
    assert np.isfinite(g).all()
    values = np.dstack([g, np.abs(g[:, :, -3:])])
    relative = values - values.mean(axis=1, keepdims=True)
    cat = np.array([[r["category"]] * 3 for r in rows])
    return np.dstack([cat, values, relative]).reshape(len(rows) * 3, -1)


def train_predict(train, test):
    labels = np.array([r["rankings"] for r in train])
    best = np.eye(3)[labels[:, :, 0]].mean(axis=1)
    model = HistGradientBoostingRegressor(
        max_iter=150,
        max_leaf_nodes=15,
        learning_rate=0.08,
        l2_regularization=2,
        categorical_features=[0],
        early_stopping=False,
        random_state=11,
    )
    model.fit(features(train), best.flatten())
    return model.predict(features(test)).reshape(-1, 3)


def merge():
    out = []
    files = ["cnn.jsonl", "vlm.jsonl"]
    if Path("known.jsonl").exists():
        files.append("known.jsonl")
    for predictions in zip(*(read(f) for f in files), strict=True):
        assert len({p["key"] for p in predictions}) == 1
        record = {k: v for pred in predictions for k, v in pred.items()}
        out.append(json.dumps(record, separators=(",", ":")))
    Path("scores.jsonl.gz").write_bytes(gzip.compress(("\n".join(out) + "\n").encode(), mtime=0))


def load(replication=False, include_known=False):
    rows = read("sample.jsonl")
    scores = read("scores.jsonl.gz")
    if replication:
        rows += read("replication/sample.jsonl")
        scores += read("replication/scores.jsonl.gz")
    train = read("train.jsonl")
    assert [r["key"] for r in rows] == [r["key"] for r in scores]
    meshes = np.array([r["mesh"] for r in rows])
    dev = np.array([i for i, r in enumerate(rows) if r["split"] == "valid"])
    test = np.array([i for i, r in enumerate(rows) if r["split"] == "test"])
    expected = (5476, 607, 1711) if replication else (5476, 316, 900)
    assert (len(train), len(dev), len(test)) == expected
    assert not set(meshes[dev]) & set(meshes[test])
    assert not set(meshes) & {r["mesh"] for r in train}
    geom = train_predict(train, rows)
    original = np.array([r["geometry"] for r in rows], float)
    experts = [*EXPERTS, "known"] if include_known else EXPERTS
    raw = {k: np.array([s[k] for s in scores]) for k in experts[1:]}
    raw.update(
        geometry=geom, above=original[:, :, 2], entropy=original[:, :, 4], area=original[:, :, 0]
    )
    x = np.stack([raw[k] for k in experts], axis=-1)
    x -= x.mean(axis=1, keepdims=True)
    x /= x[dev].std(axis=(0, 1))
    # Equal weight per model family. CNN contributes once via mean of its three variants.
    raw["consensus"] = (x[:, :, 0] + x[:, :, 1:4].mean(axis=2) + x[:, :, 4:].mean(axis=2)) / 3
    labels = np.array([r["rankings"] for r in rows])
    return rows, meshes, dev, test, x, raw, labels


def fit(x, y, ranking=None, offset=0, penalty=1):
    # Conditional logit on the three alternatives. Optional Plackett-Luce term
    # for the second choice among the two remaining alternatives.
    if ranking is not None:
        ix = np.arange(len(y))
        difference = x[ix, ranking[:, 1]] - x[ix, ranking[:, 2]]

    def objective(w):
        s = offset + x @ w
        loss = logsumexp(s, axis=1).sum() - (y * s).sum() + penalty * (w @ w)
        grad = np.einsum("ij,ijk->k", softmax(s, axis=1) - y, x) + 2 * penalty * w
        if ranking is not None:
            d = s[ix, ranking[:, 1]] - s[ix, ranking[:, 2]]
            loss += np.logaddexp(0, -d).sum()
            grad -= difference.T @ (1 / (1 + np.exp(d)))
        return loss, grad

    opt = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def metric(score, ranks):
    # shape (menu, recipient, candidate); allow shared or donor-specific decisions
    if score.ndim == 2:
        score = score[:, None, :]
    best = score.argmax(axis=2)
    return np.stack(
        [(best == ranks[:, :, 0]).mean(axis=1), (best == ranks[:, :, 2]).mean(axis=1)], axis=-1
    )


def summary(a):
    means = a.mean(axis=0)
    return {"chosen_best": float(means[0]), "chosen_worst": float(means[1])}


def compare(new, baseline, meshes):
    # Resample whole meshes and retain all their menus. Ratios weight menus equally.
    units, ix = np.unique(meshes, return_inverse=True)
    totals = np.zeros((len(units), 2))
    np.add.at(totals, ix, new - baseline)
    n = np.bincount(ix)
    picked = np.random.default_rng(91).integers(len(units), size=(5000, len(units)))
    dist = totals[picked].sum(axis=1) / n[picked].sum(axis=1)[:, None]
    lo, hi = np.quantile(dist, [0.025, 0.975], axis=0)
    delta = (new - baseline).mean(axis=0)
    return {
        k: [float(delta[j]), float(lo[j]), float(hi[j])]
        for j, k in enumerate(["chosen_best_delta", "chosen_worst_delta"])
    }


def direct(x, labels, dev, test, meshes):
    ref = EYE[labels[:, :, 0]]
    donor = ref[:, ::-1]
    worst = EYE[labels[:, ::-1, 2]]
    yy = ref[dev].reshape(-1, 3)
    decisions = {"one_person": metric(donor[test], labels[test])}
    for name, annotations in [
        ("automatic", []),
        ("one_best", [donor]),
        ("best_and_worst", [donor, worst]),
    ]:
        signals = [np.repeat(x[:, None], 2, axis=1)] + [v[:, :, :, None] for v in annotations]
        feat = np.concatenate(signals, axis=3)
        w = fit(feat[dev].reshape(-1, 3, feat.shape[-1]), yy)
        decisions[name] = metric(feat[test] @ w, labels[test])
    base = decisions["automatic"]
    reports = {k: {**summary(v), **compare(v, base, meshes[test])} for k, v in decisions.items()}
    reports["ranking_over_one"] = compare(
        decisions["best_and_worst"], decisions["one_best"], meshes[test]
    )
    return decisions, reports


def sparse(x, labels, raw, dev, test, meshes):
    # Learning curves on earlier validation meshes, using exactly one ranking or top vote per menu.
    results = {}
    baseline = metric(raw["consensus"][test], labels[test])
    for budget in (32, 128, 316):
        scores = {k: [] for k in ("one_best", "best_and_worst", "vlm_labels", "consensus_labels")}
        for seed in range(20):
            rng = np.random.default_rng(seed)
            ix = rng.permutation(dev)[:budget]
            rank = labels[ix, rng.integers(2, size=len(ix))]
            target = EYE[rank[:, 0]]
            estimators = {
                "one_best": fit(x[ix], target),
                "best_and_worst": fit(x[ix], target, rank),
            }
            for key in ("vlm", "consensus"):
                estimators[key + "_labels"] = fit(x[ix], EYE[raw[key][ix].argmax(axis=1)])
            for key, w in estimators.items():
                scores[key].append(metric(x[test] @ w, labels[test]))
        means = {k: np.mean(v, axis=0) for k, v in scores.items()}
        best = means["one_best"]
        results[budget] = {k: summary(a) for k, a in means.items()}
        results[budget]["one_best_vs_consensus"] = compare(best, baseline, meshes[test])
        results[budget]["one_best_vs_consensus_labels"] = compare(
            best, means["consensus_labels"], meshes[test]
        )
        results[budget]["rank_vs_best"] = compare(means["best_and_worst"], best, meshes[test])
        rates = np.array(scores["one_best"]).mean(axis=1)[:, 0]
        results[budget]["best_seed_sd"] = float(rates.std())
    return results


def extra(x, labels, dev, test, meshes):
    # After calibrating on the entire validation set, can extra labels help?
    old_x = np.repeat(x[dev], 2, axis=0)
    old_y = EYE[labels[dev, :, 0].flatten()]
    prior = fit(old_x, old_y)
    scores = x @ prior
    baseline = metric(scores[test], labels[test])
    splits = list(GroupKFold(5).split(test, groups=meshes[test]))
    results = {}
    for budget in (128, 512):
        effects = {k: [] for k in ("human", "automatic")}
        for seed in range(10):
            rng = np.random.default_rng(seed)
            per_label = {k: np.zeros_like(baseline) for k in effects}
            for train, holdout in splits:
                ix = rng.choice(test[train], budget, replace=False)
                eval_ix = test[holdout]
                assert not set(meshes[ix]) & set(meshes[eval_ix])
                votes = labels[ix, rng.integers(2, size=len(ix)), 0]
                for key, y in [
                    ("human", EYE[votes]),
                    ("automatic", EYE[scores[ix].argmax(axis=1)]),
                ]:
                    w = fit(np.concatenate([old_x, x[ix]]), np.concatenate([old_y, y]))
                    per_label[key][holdout] = metric(x[eval_ix] @ w, labels[eval_ix])
            for k, v in per_label.items():
                effects[k].append(v)
        a, h = [np.mean(effects[k], axis=0) for k in ("automatic", "human")]
        results[budget] = {
            "human": summary(h),
            "automatic": summary(a),
            "human_vs_prior": compare(h, baseline, meshes[test]),
            "human_vs_automatic": compare(h, a, meshes[test]),
        }
    return results


def main():
    rows, meshes, dev, test, x, raw, labels = load(include_known="--known" in sys.argv)
    baseline = {k: summary(metric(v[test], labels[test])) for k, v in raw.items()}
    values, same = direct(x, labels, dev, test, meshes)
    duration = np.array([rows[k]["durations"] for k in test]).reshape(-1, 3)
    sample = {
        "test_votes": len(duration),
        "test_meshes": len(set(meshes[test])),
        "raw_best_duration_quartiles": np.quantile(duration[:, 0], [0.25, 0.5, 0.75]).tolist(),
        "raw_later_duration_median": float(np.median(duration.max(axis=1))),
        "raw_best_duration_at_most_2400": float((duration[:, 0] <= 2400).mean()),
        "best_duration_before_worst": float((duration[:, 0] < duration[:, 2]).mean()),
        "by_camera_slot": EYE[labels[test, :, 0]].mean(axis=(0, 1)).tolist(),
    }
    result = {
        "sample": sample,
        "frozen": baseline,
        "same_menu": same,
        "sparse": sparse(x, labels, raw, dev, test, meshes),
        "additional": extra(x, labels, dev, test, meshes),
    }
    categories = np.array([rows[k]["mesh"].rsplit("_", 1)[0] for k in test])
    result["categories"] = {
        name: {
            "n": int((categories == name).sum()),
            **{k: summary(v[categories == name]) for k, v in values.items()},
        }
        for name in np.unique(categories)
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--merge"]:
        merge()
    else:
        main()
