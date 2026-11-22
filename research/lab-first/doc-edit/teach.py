"""Exploratory: train with one reviewer per new render, evaluate on unseen families."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from analyze import ci, decisions, fit, load


def cal_qwen(seed, targets):
    # Three anonymous reviewer decisions per seed render.
    x = np.repeat(seed.margin.to_numpy(), 3).reshape(-1, 1)
    y = (seed.votes.to_numpy()[:, None] > np.arange(3)).flatten()
    model = LogisticRegression(C=1).fit(x, y)
    return model.predict_proba(targets.margin.to_numpy().reshape(-1, 1))[:, 1]


def score(test, p):
    d = decisions(test.assign(risk=p))
    result = d[["source"]].copy()
    result["risk"] = d.chosen_votes / 3
    result["majority"] = (d.chosen_votes >= 2).astype(float)
    loss = p * p - 2 * p * test.votes / 3 + test.votes / 3
    result["brier"] = loss.groupby(test.family).mean()
    return result


def train(data):
    measurements = []
    for fold in range(3):
        train = data[data.fold != fold]
        test = data[data.fold == fold]
        reference = fit(train, test, "full")
        for draw in range(12):
            rng = np.random.default_rng(30211 + fold * 100 + draw)
            # Exactly 160 families across the two training folds, ±2 from rounding.
            ids = rng.permutation(train.family.unique())
            seed = train[train.family.isin(ids[:40])]
            new = train[train.family.isin(ids[40:158])]
            assert len(seed) == 80 and len(new) == 236
            teacher = fit(seed, new, "full")
            preds = {
                "seed": fit(seed, test, "full"),
                "calibrated_qwen": cal_qwen(seed, test),
                "full_panel": reference,
            }
            labels = {
                "teacher_soft": teacher,
                "calibrated_qwen_soft": cal_qwen(seed, new),
                "human_one": rng.binomial(1, new.votes.to_numpy() / 3),
            }
            for name, values in labels.items():
                augmented = pd.concat([seed, new.assign(votes=3 * values)])
                preds[name] = fit(augmented, test, "full")
            for name, scores in preds.items():
                measurements.append(score(test, scores).assign(method=name, draw=draw))
    return pd.concat(measurements).reset_index()


def summarize(out):
    results = {}
    for metric in ["brier", "risk", "majority"]:
        matrix = out.pivot(index=["family", "draw"], columns="method", values=metric)
        by_family = matrix.groupby("family").mean()
        gain = {
            k: ci(by_family[k] - by_family.human_one)
            for k in by_family
            if k != "human_one"
        }
        results[metric] = {"mean": by_family.mean().to_dict(), "gain_of_human": gain}
    return results


if __name__ == "__main__":
    data = load()
    data = data[(data.order < 80) & (data.version != "nojitter")]
    assert len(data) == 480 and data.margin.notna().all()
    outputs = train(data)
    Path("teaching.json").write_text(json.dumps(summarize(outputs), indent=2) + "\n")
