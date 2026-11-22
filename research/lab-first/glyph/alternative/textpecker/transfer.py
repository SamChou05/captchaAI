"""Measure additional binary human supervision for structural-error detection."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def joined():
    def rows(name):
        return {
            r["key"]: r for r in map(json.loads, Path(name + ".jsonl").read_text().splitlines())
        }

    records = rows("items")
    visual = rows("vlm")
    features = rows("features")
    assert len(records) == 996 and len({r["file"] for r in records.values()}) == 996
    records = [
        {k: r[k] for k in ("split", "source", "generator", "target", "key")}
        | {k: features[key][k] for k in ("size", "antiqa", "ocr")}
        | visual[key]
        for key, r in records.items()
    ]
    payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    Path("observations.jsonl.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))


def dataset(fresh):
    with gzip.open("observations.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    assert len({r["key"] for r in rows}) == 996
    if fresh:
        rows = [
            r
            for r in rows
            if r["split"] == "fresh"
            or (r["split"] == "train" and r["generator"] not in ("SeedDream3.0", "Qwen_Image"))
        ]
    else:
        rows = [r for r in rows if r["split"] != "fresh"]
    y = np.array([r["target"] for r in rows], int)
    size = np.array([r["size"] for r in rows])
    a = np.array([r["antiqa"] for r in rows])
    ocr = np.array([r["ocr"] for r in rows])
    qwen = np.array([r["vlm"][0] - r["vlm"][1] for r in rows])
    metrics = np.c_[a, qwen, np.log1p(size), np.log1p(ocr[:, 0]), ocr[:, 1:]]
    gen = np.array(["SD" if r["generator"] in ("SD3", "SDv15") else r["generator"] for r in rows])
    synthetic = np.array([r["source"] == "synthetic" for r in rows])
    test = np.array([r["split"] != "train" for r in rows])
    short = (ocr[:, 0] > 0) & (ocr[:, 0] <= 12)
    return metrics, gen, synthetic, test, y, short


def predict(x, ix, y):
    # Logistic regression also allows fractional pseudo-labels through expected loss.
    model = LogisticRegression(C=0.1)
    model.fit(np.tile(x[ix], (2, 1)), np.repeat([0, 1], len(ix)), sample_weight=np.r_[1 - y, y])
    return model.decision_function(x)


def trial(features, y, qwen, prior_ix, new, extra, rng):
    old = y[prior_ix]
    models = {}
    prior = predict(features, prior_ix, old)
    models["prior"] = expit(prior)
    models["more_synthetic"] = expit(
        predict(features, np.r_[prior_ix, extra], y[np.r_[prior_ix, extra]])
    )
    # A lower-dimensional model can be more reliable on small label sets.
    base = features[:, [0, 1, 5]]
    models["prior_three_scores"] = expit(predict(base, prior_ix, old))
    models["human_three_scores"] = expit(
        predict(base, np.r_[prior_ix, new], y[np.r_[prior_ix, new]])
    )
    # The last entries after the 128 synthetic examples are historical human flags.
    if len(prior_ix) > 128:
        labeled = prior_ix[128:]
        models["prior_real_only"] = expit(predict(features, labeled, y[labeled]))
        models["prior_real_scores"] = expit(predict(base, labeled, y[labeled]))
    teachers = {
        "human": y[new],
        "three_scores_soft": models["prior_three_scores"][new],
        "three_scores_hard": (models["prior_three_scores"][new] > 0.5).astype(int),
        "prior_soft": expit(prior[new]),
        "prior_hard": (prior[new] > 0).astype(int),
        "vlm_soft": expit(qwen[new]),
        "vlm_hard": (qwen[new] > 0).astype(int),
        "shuffled": rng.permutation(y[new]),
    }
    for name, label in teachers.items():
        models[name] = expit(predict(features, np.r_[prior_ix, new], np.r_[old, label]))
    # Learn only the prevalence correction from the same ratings.
    avg = y[new].mean()
    shift = brentq(lambda z: expit(prior[new] + z).mean() - avg, -60, 60)
    models["prevalence"] = expit(prior + shift)
    return models


def values(p, y):
    return {
        "accuracy": float(((p > 0.5) == y).mean()),
        "anomaly_f1": float(np.mean([f1_score(y, v > 0.5) for v in p])),
        "auc": float(np.mean([roc_auc_score(y, v) for v in p])),
        "brier": float(((p - y) ** 2).mean()),
    }


def compare(a, b, y):
    diff = ((a > 0.5) == y).mean(axis=0) - ((b > 0.5) == y).mean(axis=0)
    draws = np.random.default_rng(29).choice(diff, size=(5000, len(y)), replace=True)
    return [float(diff.mean()), *np.quantile(draws.mean(axis=1), [0.025, 0.975])]


def evaluate(prepared, y, gen, test, synthetic, qwen, history, budget, short):
    out = {}
    real = ~synthetic & ~test
    nseed = 20
    for seed in range(nseed):
        rng = np.random.default_rng(seed)
        artificial = rng.permutation(np.flatnonzero(synthetic))
        prior_s = artificial[:128]
        extra = artificial[128 : 128 + budget]
        for family, features in prepared.items():
            choices = rng.permutation(np.flatnonzero(real & (gen != family)))
            selected = choices[history : history + budget]
            assert len(selected) == budget
            ix = np.r_[prior_s, choices[:history]]
            pred = trial(features, y, qwen, ix, selected, extra, rng)
            held = np.flatnonzero(gen[test] == family)
            for k, arr in pred.items():
                if k not in out:
                    out[k] = np.empty((nseed, test.sum()))
                out[k][seed, held] = arr[test][held]
    ref = y[test]
    human = out["human"]
    summary = {k: {**values(p, ref), "human_gain": compare(human, p, ref)} for k, p in out.items()}
    summary["three_score_direct_gain"] = compare(
        out["human_three_scores"], out["prior_three_scores"], ref
    )
    summary["human_vs_qwen_raw"] = compare(human, expit(qwen[test])[None], ref)
    if budget == 128:

        def subset(ix):
            return {
                "count": int(ix.sum()),
                "human": float(((human[:, ix] > 0.5) == ref[ix]).mean()),
                "prior": float(((out["prior"][:, ix] > 0.5) == ref[ix]).mean()),
                "human_gain_vs_pseudo": compare(
                    human[:, ix], out["three_scores_hard"][:, ix], ref[ix]
                ),
                "human_gain_vs_more_synthetic": compare(
                    human[:, ix], out["more_synthetic"][:, ix], ref[ix]
                ),
            }

        summary["short"] = subset(short[test])
        summary["families"] = {g: subset(gen[test] == g) for g in prepared}
    return summary


def run(fresh):
    x, gen, synthetic, test, y, short = dataset(fresh)
    qwen = x[:, 1]
    raw = {
        "n": len(y),
        "n_test": int(test.sum()),
        "anomalies": int(y[test].sum()),
        "vlm": values(expit(qwen[test])[None], y[test]),
        "antiqa_auc": float(roc_auc_score(y[test], -x[test, 0])),
        "ocr_auc": float(roc_auc_score(y[test], -x[test, 5])),
    }
    prepared = {
        g: StandardScaler().fit(x[(~test) & (gen != g)]).transform(x).clip(-4, 4)
        for g in np.unique(gen[test])
    }
    out = {"sample": raw}
    for h in [0, 24]:
        for budget in [32, 128]:
            out[f"history{h}_budget{budget}"] = evaluate(
                prepared, y, gen, test, synthetic, qwen, h, budget, short
            )
    out["history128_budget24"] = evaluate(prepared, y, gen, test, synthetic, qwen, 128, 24, short)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["--merge"]:
        joined()
    print(json.dumps({"official": run(False), "fresh": run(True)}, indent=2))
