"""Measure how a feasibility label transfers to requirements on new generated websites."""

import csv
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def fit(x, y, picked, test):
    scale = StandardScaler().fit(x[picked])
    model = LogisticRegression(C=1).fit(scale.transform(x[picked]), y[picked])
    return model.predict_proba(scale.transform(x[test]))[:, 1]


def predict(rows):
    y = np.array([int(r["label"]) for r in rows])
    agent = np.array([int(r["agent"] == "DONE") for r in rows])
    short = np.array([int(r["reader"]) for r in rows])
    clear = np.array([int(r["clear"]) for r in rows], bool)
    gate = np.where(clear, short, agent)
    sites = np.array([r["web"] for r in rows])
    train = np.flatnonzero([r["split"] == "train" for r in rows])
    test = np.array([r["split"] == "test" for r in rows])
    assert set(sites[train]).isdisjoint(sites[test])
    names = [
        "changed_fraction",
        "mean_absolute_change",
        "local_change",
        "task_words",
        "expected_words",
        "reader",
        "clear",
    ]
    x = np.column_stack(
        [np.array([[float(r[k]) for k in names] for r in rows]), short * clear]
    )
    features = {"first": x, "both": np.column_stack([x, agent])}
    labels = {"human": y, "reader": short, "agent": agent, "routed": gate}
    predictions = {
        "train_prevalence": np.full((1, sum(test)), np.mean(y[train])),
        "pixel_change": (x[test, 0] > 0)[None, :].astype(float),
        "reader": short[test][None, :],
        "agent": agent[test][None, :],
        "routed": gate[test][None, :],
    }
    rng = np.random.default_rng(52391)
    for _ in range(200):
        picked = rng.choice(train, 64, replace=False)
        for feat, data in features.items():
            for name, target in labels.items():
                probs = fit(data, target, picked, test)
                predictions.setdefault(feat + "_" + name, []).append(probs)
    n_steps = np.array([int(row["n_actions"]) for row in rows])
    subsets = {
        "all": np.ones(len(rows), bool),
        "clear": clear,
        "unclear": ~clear,
        "disagreement": agent != short,
        "agent_stopped_after_one": n_steps == 1,
        "agent_used_more_actions": n_steps > 1,
    }
    meta = {}
    for split, idx in [("train", train), ("test", np.flatnonzero(test))]:
        meta[split] = {
            "cases": len(idx),
            "sites": len(set(sites[idx])),
            "feasible": int(sum(y[idx])),
            "reader_clear": int(sum(clear[idx])),
            "n_actions_median": float(np.median(n_steps[idx])),
            "n_actions_mean": float(np.mean(n_steps[idx])),
            "agent_errors": int(
                sum(rows[i]["agent"] not in ("DONE", "FAILED") for i in idx)
            ),
        }
    return (
        y[test],
        sites[test],
        {k: v[test] for k, v in subsets.items()},
        predictions,
        meta,
    )


def summarize(y, sites, subsets, predictions, meta):
    pairs = [("agent", "reader"), ("routed", "agent")]
    for feat in ["first", "both"]:
        comparators = [feat + "_" + k for k in ("reader", "agent", "routed")] + [
            "reader",
            "agent",
            "routed",
        ]
        pairs.extend((feat + "_human", k) for k in comparators)
    result = {"composition": meta, "subsets": {}}
    for part, idx in subsets.items():
        subset = y[idx]
        _, group = np.unique(sites[idx], return_inverse=True)
        nsites = len(set(group))
        rng = np.random.default_rng(41511)
        weights = rng.multinomial(nsites, np.full(nsites, 1 / nsites), size=10000)
        sizes = weights @ np.bincount(group)

        def ci(values, weights=weights, group=group, sizes=sizes):
            return np.quantile(
                weights @ np.bincount(group, weights=values) / sizes, [0.025, 0.975]
            ).tolist()

        table = {
            "n": len(subset),
            "feasible": int(subset.sum()),
            "sites": nsites,
            "models": {},
            "differences": {},
        }
        by_model = {}
        for name, scores in predictions.items():
            p = np.asarray(scores)[:, idx]
            accuracy = ((p >= 0.5) == subset).mean(axis=0)
            brier = ((p - subset) ** 2).mean(axis=0)
            pos, neg = [
                float(accuracy[subset == j].mean()) if any(subset == j) else None
                for j in (1, 0)
            ]
            by_model[name] = (accuracy, brier)
            table["models"][name] = {
                "accuracy": float(accuracy.mean()),
                "accuracy_ci": ci(accuracy),
                "balanced_accuracy": (pos + neg) / 2
                if pos is not None and neg is not None
                else None,
                "sensitivity": pos,
                "specificity": neg,
                "brier": float(brier.mean()),
            }
        for left, right in pairs:
            acc, brier = np.array(by_model[left]) - by_model[right]
            table["differences"][left + " vs " + right] = {
                "accuracy_delta": float(acc.mean()),
                "accuracy_ci": ci(acc),
                "brier_delta": float(brier.mean()),
                "brier_ci": ci(brier),
            }
        result["subsets"][part] = table
    return result


if __name__ == "__main__":
    with open("unit_features.csv") as f:
        rows = list(csv.DictReader(f))
    print(json.dumps(summarize(*predict(rows)), indent=2, allow_nan=False))
