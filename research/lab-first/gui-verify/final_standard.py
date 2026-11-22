"""Exploratory checks using the released adjudication as a dependent reference."""

import json

import numpy as np
from scipy.special import expit

from analysis import OUT, fit, ms_data, stable_hash, summarize


def evaluate(rows, add_screen):
    folds = np.array([stable_hash("site/18031/" + r["group"]) % 5 for r in rows])
    features = np.array(
        [r["features"] + ([2 * r["screen"] - 1] if add_screen else []) for r in rows]
    )
    y = np.array([r["final_human_outcome_label"] for r in rows])
    raw_scores = []
    examples = []
    route = []
    for i, r in enumerate(rows):
        train = np.where(folds != folds[i])[0]
        uv = r["raw"]["uv"]
        raw = dict(uv=uv)
        auto = fit(features[train], y[train], np.ones(len(train)))
        raw["auto"] = float(expit(features[i] @ auto))
        if add_screen:
            raw["screen"] = r["screen"]
            if uv != y[i]:
                examples.append(
                    dict(
                        task=r["task_id"],
                        screen=r["screen"],
                        evidence=r["category"],
                        uv=uv,
                        blind=[p["label"] for p in r["people"]],
                        final=int(y[i]),
                    )
                )
            if uv != int(r["screen"] >= 0.5):
                route.append(
                    dict(
                        task=r["task_id"],
                        conclusive=r["category"] != "U",
                        fix=bool(y[i] != uv),
                    )
                )
        per_worker = []
        for p in r["people"]:
            # Exclude the probe worker's own blind vote from training features.
            # The released adjudications may incorporate any person's judgment.
            pairs = []
            for j in train:
                peers = [v for v in rows[j]["people"] if v["worker"] != p["worker"]]
                for peer in peers:
                    pairs.append((j, 2 * peer["label"] - 1, 1 / len(peers)))
            idx, v, w = map(np.array, zip(*pairs))
            b = fit(np.column_stack((features[idx], v)), y[idx], w)
            aug = float(expit(np.r_[features[i], 2 * p["label"] - 1] @ b))
            per_worker.append(dict(**raw, aug=aug))
        raw_scores.append(per_worker)
    scores = {"acc": {}, "brier": {}}
    for name in raw_scores[0][0]:
        by_task = [np.array([v[name] for v in item]) for item in raw_scores]
        scores["acc"][name] = np.array(
            [np.mean((v >= 0.5) == t) for v, t in zip(by_task, y)]
        )
        scores["brier"][name] = np.array(
            [np.mean((v - t) ** 2) for v, t in zip(by_task, y)]
        )
    report = summarize(rows, scores, [("aug", "auto"), ("aug", "uv")])
    if add_screen:
        report.update(uv_errors=examples, overrides=route)
    return report


def main():
    rows = ms_data()
    sub = [r for r in rows if "screen" in r]
    result = {
        "all": evaluate(rows, False),
        "matched": evaluate(sub, False),
        "screen": evaluate(sub, True),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "final_standard.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result.items():
        print(name, r["methods"], r["differences"]["aug vs auto"])


if __name__ == "__main__":
    main()
