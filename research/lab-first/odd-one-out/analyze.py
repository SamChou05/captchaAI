"""Fit a fixed similarity mixture to 128 extra votes and evaluate its transfer."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

from labels import clskey
from packet import images

DRAWS = 100
SEED = 716
REG = 0.02


def generalist(rows, folder=Path(".")):
    path = folder / "qwen.jsonl"
    direct = {}
    if path.exists():
        items = list(map(json.loads, path.open()))
        assert [r["index"] for r in items] == list(range(len(rows)))
        logits = np.array([v["logits"] for v in items])
        direct["qwen"] = logits.mean(axis=1).argmax(axis=1)
    if (folder / "reader.csv").exists():
        reader = list(csv.reader((folder / "reader.csv").open()))
        assert [x[0] for x in reader] == [f"T{i + 1:03d}" for i in range(len(rows))]
        direct["codex"] = np.array(
            [
                r["files"].index(images(r)["ABC".index(c)])
                for r, (_, c) in zip(rows, reader, strict=True)
            ]
        )
    return direct


def loss(w, x, y, prior):
    logits = x @ w
    p = softmax(logits, axis=1)
    dev = w - prior
    value = np.mean(logsumexp(logits, axis=1) - (y * logits).sum(axis=1)) + REG / 2 * (
        dev @ dev
    )
    grad = ((p - y)[..., None] * x).sum(axis=1).mean(axis=0) + REG * dev
    return value, grad


def fit(rows, votes, eligible, channels, features, vlms):
    donor = np.flatnonzero([r["arm"] == "train" for r in rows])
    assert len(donor) == 192
    x = features - features.mean(axis=1, keepdims=True)
    scale = x[donor].std(axis=(0, 1))
    x = x / scale
    w = {c: v[None, :] for c, v in zip(channels, np.eye(len(channels)), strict=True)}
    w["ensemble"] = (w["aligned"] + w["dino"]) / 2
    prior = w["ensemble"][0]
    choices = {}
    for key in ["aligned", "aligned_dot", "head", "dino", "ensemble"]:
        choices[key] = (x @ w[key][0]).argmax(axis=1)
    choices.update(vlms)
    learned = {
        name: [] for name in ["human", "random", *["auto_" + k for k in choices]]
    }
    rng = np.random.default_rng(SEED)
    for draw in range(DRAWS):
        ix = rng.choice(donor, 128, replace=False)
        target = {
            "human": [rng.choice(votes[i, eligible[i]]) for i in ix],
            "random": rng.integers(3, size=len(ix)),
        }
        target.update({"auto_" + k: v[ix] for k, v in choices.items()})
        for k, labels in target.items():
            y = np.eye(3)[labels]
            res = minimize(
                loss,
                prior,
                args=(x[ix], y, prior),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0, None)] * len(prior),
            )
            assert res.success
            learned[k].append(res.x)
    w.update({k: np.array(v) for k, v in learned.items()})
    return w, scale


def interval(values, labels=None):
    """Paired percentile interval, resampling classes or items after averaging fits."""
    if labels is not None:
        ids = np.unique(labels)
        sums = np.array([values[labels == i].sum() for i in ids])
        counts = np.array([np.sum(labels == i) for i in ids])
    else:
        sums = values
        counts = np.ones(len(values))
    ix = np.random.default_rng(SEED + 1).integers(len(sums), size=(2000, len(sums)))
    v = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
    return [float(x) for x in np.quantile(v, [0.025, 0.975])]


def classify(features, weights, real):
    n = 12 if real else 8
    assert len(features) == 40 * n
    x = features.reshape(-1, features.shape[-1])
    result = {}
    for k, w in weights.items():
        scores = []
        for part in np.array_split(w, max(1, len(w) // 10)):
            pred = (
                (x @ part.astype("float32").T)
                .reshape(40, n, 40, 12, len(part))
                .argmax(axis=2)
            )
            correct = pred == np.arange(40)[:, None, None, None]
            use = ~np.eye(12, dtype=bool) if real else np.ones((n, 12), bool)
            scores.append(correct[:, use].mean(axis=1).T)
        result[k] = np.concatenate(scores)
    h = result["human"].mean(axis=0)
    return {
        name: dict(
            accuracy=x.mean(),
            first_draw=x[0].mean(),
            draw_sd=x.mean(axis=1).std(),
            human_minus_ci=interval(h - x.mean(axis=0)),
        )
        for name, x in result.items()
    }


def normalize_ranks(x):
    a = rankdata(x, axis=-1)
    a -= a.mean(axis=-1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def ratings(x, target, weights):
    # Resample pairs, recompute ranks and average correlations across fits.
    rng = np.random.default_rng(SEED + 2)
    idx = rng.integers(len(target), size=(500, len(target)))
    ranks = normalize_ranks(target[idx])
    nom = normalize_ranks(target)
    results = {}
    bootstrap = {}
    for name, w in weights.items():
        sim = w @ x.T
        vals = normalize_ranks(sim) @ nom
        results[name] = dict(
            spearman=vals.mean(), first_draw=vals[0], draw_sd=vals.std()
        )
        boots = []
        for chunk, ref in zip(
            np.array_split(idx, 25), np.array_split(ranks, 25), strict=True
        ):
            r = normalize_ranks(sim[:, chunk]).mean(axis=0)
            boots.extend((r * ref).sum(axis=-1))
        bootstrap[name] = np.array(boots)
    for name, v in bootstrap.items():
        results[name]["human_minus_ci"] = np.quantile(
            bootstrap["human"] - v, [0.025, 0.975]
        ).tolist()
    return results


def test_votes(rows, votes, rt, weights, x, vlms):
    preds = {k: (x @ w.T).argmax(axis=1).T for k, w in weights.items()}
    preds.update({k: v[None, :] for k, v in vlms.items()})
    report = {}
    for kind in ("within_class", "between_class", "class_border"):
        indices = np.array(
            [i for i, r in enumerate(rows) if r["arm"] == "test" and r["kind"] == kind]
        )
        a = votes[indices]
        unanim = (a[:, :3] == a[:, 0, None]).all(axis=1)
        key = a[unanim, 0]
        replication = (a[unanim, 3:] == key[:, None]).mean(axis=1)
        freq = np.eye(3)[a].sum(axis=1)
        same = (freq * (freq - 1)).sum(axis=1) / 20
        info = dict(
            n=len(a),
            median_ms=float(np.median(rt[indices])),
            human_pair_agreement=same.mean(),
            unanimous_three=int(unanim.sum()),
            replicated_key_accuracy=replication.mean(),
            key_heldout_median_ms=float(np.median(rt[indices[unanim], 3:])),
            unanimous_five=int((freq.max(axis=1) == 5).sum()),
        )
        families = (
            np.array([rows[i]["files"][0][:9] for i in indices])
            if kind == "within_class"
            else None
        )
        yes = np.array([clskey(rows[i]["files"]) for i in indices])
        if kind == "class_border":
            assert (yes >= 0).all()
            info["known_class_human"] = (a == yes[:, None]).mean()
        table = {}
        learned = (preds["human"][:, indices, None] == a).mean(axis=(0, 2))
        for name, p in preds.items():
            match = (p[:, indices, None] == a).mean(axis=(0, 2))
            key_acc = (p[:, indices[unanim]] == key).mean(axis=0)
            table[name] = dict(
                vote_agreement=match.mean(),
                human_minus_ci=interval(learned - match, families),
                consensus_key_agreement=key_acc.mean(),
                people_minus_model_key_ci=interval(
                    replication - key_acc,
                    families[unanim] if families is not None else None,
                ),
            )
            if kind == "class_border":
                table[name]["known_class_accuracy"] = (p[:, indices] == yes).mean()
        report[kind] = dict(summary=info, models=table)
    return report


def main():
    rows = json.load(open("roster.json"))
    labels = np.load("judgments.npz")
    feats = np.load("kernels.npz")
    vlms = generalist(rows)
    w, scale = fit(
        rows,
        labels["votes"],
        labels["eligible"],
        feats["channels"],
        feats["levels"].astype(float),
        vlms,
    )
    report = {
        "weights": {
            k: dict(zip(feats["channels"], v.mean(axis=0), strict=True))
            for k, v in w.items()
        }
    }
    raw = {k: v / scale for k, v in w.items()}
    for task in ["rendition", "real"]:
        report[task] = classify(feats[task].astype(np.float32), raw, task == "real")
    report["ratings"] = ratings(feats["ratings"], labels["ratings"], raw)
    report["levels"] = test_votes(
        rows, labels["votes"], labels["rt"], raw, feats["levels"], vlms
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
