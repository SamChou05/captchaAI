"""Transfer broad semantic donor votes and evaluate fast-consensus items on fresh classes."""

import json
from pathlib import Path

import numpy as np

from analyze import classify, fit, generalist, interval, ratings, test_votes

FOLDER = Path("followup")


def train(folder):
    rows = json.load((folder / "roster.json").open())
    choice = np.load(folder / "judgments.npz")
    x = np.load(folder / "kernels.npz")
    models = generalist(rows, folder)
    w, scale = fit(
        rows,
        choice["votes"],
        choice["eligible"],
        x["channels"],
        x["levels"].astype(float),
        models,
    )
    return {k: v / scale for k, v in w.items()}


def fast_test(weights):
    roster = json.load(open("followup/roster.json"))
    ix = np.array([i for i, r in enumerate(roster) if r["arm"] == "fast"])
    classes = np.array([roster[i]["files"][0][:9] for i in ix])
    labels = np.load("followup/judgments.npz")
    x = np.load("followup/kernels.npz")["levels"][ix]
    votes = labels["votes"][ix]
    rt = labels["rt"][ix]
    assert (votes[:, :4] == votes[:, 0, None]).all()
    assert (np.median(rt[:, :4], axis=1) <= 1750).all()
    key = votes[:, 0]
    scores = {
        k: ((x @ w.T).argmax(axis=1) == key[:, None]).mean(axis=1)
        for k, w in weights.items()
    }
    scores.update(
        {k: (v[ix] == key).astype(float) for k, v in generalist(roster, FOLDER).items()}
    )
    person = (votes[:, 4] == key).astype(float)
    report = {}
    for condition, m in [
        ("all", np.ones(len(ix), bool)),
        ("aligned_miss", scores["aligned"] == 0),
    ]:
        label = classes[m]
        now = person[m]
        timing = rt[m, 4]
        table = {
            k: dict(
                correct=float(v[m].sum()),
                accuracy=v[m].mean(),
                human_minus_ci=interval(now - v[m], label),
            )
            for k, v in scores.items()
        }
        report[condition] = dict(
            n=int(m.sum()),
            classes=len(set(label)),
            human_correct=int(now.sum()),
            human_accuracy=now.mean(),
            human_ci=interval(now, label),
            human_median_ms=float(np.median(timing)),
            human_p90_ms=float(np.quantile(timing, 0.9)),
            keyed_and_three_seconds=int(((timing <= 3000) & (now == 1)).sum()),
            models=table,
        )
    common = (
        np.array([scores[k] for k in ("aligned", "dino", "qwen", "codex")]).sum(axis=0)
        == 0
    )
    report["common_misses"] = {
        "n": int(common.sum()),
        "fifth_agreed": int(person[common].sum()),
        "keys_and_three_seconds": int(
            ((rt[common, 4] <= 3000) & (person[common] == 1)).sum()
        ),
        "ids": [f"T{i + 1:03d}" for i in ix[common]],
    }
    return report


def main():
    a = train(Path("."))
    b = train(FOLDER)
    b["within_128"] = a["human"]
    b["original_ensemble"] = a["ensemble"]
    report = {}
    rows = json.load(open("roster.json"))
    labels = np.load("judgments.npz")
    x = np.load("kernels.npz")
    for task in ["rendition", "real"]:
        report[task] = classify(x[task].astype(np.float32), b, task == "real")
    report["ratings"] = ratings(x["ratings"], labels["ratings"], b)
    report["levels"] = test_votes(
        rows, labels["votes"], labels["rt"], b, x["levels"], generalist(rows)
    )
    a["broad_128"] = b["human"]
    report["fast"] = fast_test(a)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
