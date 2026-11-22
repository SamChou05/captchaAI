"""Incremental value of one original rating against an independent rating target."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from fetch import choose, records
from votes import load

MODELS = ["davinci", "kling", "ltx2.3", "mova", "nava", "ovi", "seedance"]
AV = [
    "full",
    "short",
    "cos_full",
    "cos_short",
    "match2",
    "match8",
    "cos_match2",
    "cos_match8",
    "zero",
    "expected",
    "duration",
    *MODELS,
]
METHODS = {
    "stage1": ["cos_full"],
    "short": ["short"],
    "sync": ["full"],
    "sync+one": ["full", "ordinal"],
    "sync+good": ["full", "good"],
    "sync+related": ["full", "related"],
    "generator": MODELS,
    "av": AV,
    "av+one": [*AV, "ordinal"],
    "av+good": [*AV, "good"],
    "av+notbad": [*AV, "notbad"],
    "av+related": [*AV, "related"],
    "av+four": [*AV, "good", "notbad", "related"],
    "av+sham": [*AV, "sham"],
    "one": ["ordinal"],
}


def features(scorefile):
    data = pd.DataFrame(records(scorefile))
    assert data.id.is_unique
    for offset in [1, 2, 4, 8]:
        for prefix in ["", "cos_"]:
            key = f"{prefix}{offset}_"
            data[f"{prefix}match{offset}"] = (
                data[key + "early"]
                + data[key + "late"]
                - data[key + "delay"]
                - data[key + "advance"]
            ) / 2
    temporal = []
    for row in records("synchformer.jsonl"):
        p = np.array(row["scores"]["0"])
        temporal.append(
            {
                "id": row["id"],
                "zero": p[10],
                "expected": -p @ abs(np.arange(-10, 11) / 5),
            }
        )
    return data.merge(pd.DataFrame(temporal), on="id", validate="one_to_one")


def design(d):
    d = d.copy()
    d["ordinal"] = d["vote"].clip(lower=0)
    d["good"] = (d["vote"] == 2).astype(int)
    d["notbad"] = (d["vote"] >= 1).astype(int)
    d["related"] = (d["vote"] >= 0).astype(int)
    for m in MODELS:
        d[m] = (d.model == m).astype(int)
    d["fold"] = d.uid.map(lambda v: int(hashlib.sha256(v.encode()).hexdigest(), 16) % 5)
    d["w"] = 1 / d.groupby("id").id.transform("size")
    rng = np.random.default_rng(345)
    d["sham"] = d.groupby(["model", "fold"]).ordinal.transform(
        lambda x: rng.permutation(x)
    )
    return d


def dataset(feats, peer=False):
    rows = []
    allowed = {r["id"] for r in choose(20).values()}
    for row in load():
        if row["id"] not in allowed:
            continue
        for j, v in enumerate(row["votes"]):
            others = row["votes"][:j] + row["votes"][j + 1 :]
            if peer and not others:
                continue
            target = np.mean(np.maximum(others, 0)) if peer else row["target"]
            rows.append(
                {
                    "id": row["id"],
                    "uid": row["uid"],
                    "model": row["model"],
                    "n_labels": row["n_labels"],
                    "vote": v,
                    "target": target,
                    "split": row["split"],
                }
            )
    return design(pd.DataFrame(rows).merge(feats, on="id", validate="many_to_one"))


def predict(train, test, cols):
    # Weighted centering prevents multiply-rated clips having extra weight.
    x = train[cols].to_numpy()
    mu = np.average(x, axis=0, weights=train.w)
    std = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=train.w))
    std[std < 1e-10] = 1.0
    model = Ridge(alpha=10).fit((x - mu) / std, train.target, sample_weight=train.w)
    return np.clip(model.predict((test[cols].to_numpy() - mu) / std), 0, 2)


def interval(values):
    # Input indexed by prompt, with equal weight per clip. A repeated prompt
    # brings all its clips together into each bootstrap sample.
    a = values.groupby(level=0).agg(["sum", "size"])
    ix = np.random.default_rng(4568).integers(len(a), size=(5000, len(a)))
    x = a["sum"].to_numpy()[ix].sum(1) / a["size"].to_numpy()[ix].sum(1)
    return [float(values.mean()), *np.quantile(x, [0.025, 0.975]).tolist()]


def top4(rows, pred):
    cols = ["uncalibrated", "av", "av+one", "av+good", "sync+one", "one"]
    y = rows.target.to_numpy()
    x = pred[cols].to_numpy()
    positions = rows.groupby("id", sort=False).indices
    rng = np.random.default_rng(897)
    starts = np.array([v[0] for v in positions.values()])
    sizes = np.array([len(v) for v in positions.values()])
    assert all(v[-1] - v[0] + 1 == len(v) for v in positions.values())
    wins = []
    for draw in range(1000):
        ids = starts + rng.integers(sizes)
        ix = rng.permutation(ids)[: len(ids) // 4 * 4].reshape(-1, 4)
        actual = y[ix]
        best = actual == actual.max(1, keepdims=True)
        keep = ~best.all(1)
        p = x[ix]
        selected = p == p.max(1, keepdims=True)
        wins.append(
            ((best[:, :, None] & selected).sum(1) / selected.sum(1))[keep].mean(0)
        )
    return dict(zip(cols, np.mean(wins, axis=0), strict=True))


def compare(rows, group="fold", random_groups=False):
    pred = pd.DataFrame(index=rows.index)
    pred["uncalibrated"] = rows.full
    for key in rows[group].unique():
        test = rows[group] == key
        train = ~rows.uid.isin(rows.loc[test, "uid"])
        for name, cols in METHODS.items():
            pred.loc[test, name] = predict(rows[train], rows[test], cols)
    err = pred.sub(rows.target, axis=0)
    loss = (err * err).groupby([rows.uid, rows.id]).mean()
    mae = err.abs().groupby([rows.uid, rows.id]).mean()
    gains = {}
    for k in METHODS:
        if "+" not in k:
            continue
        baseline = k.split("+")[0]
        gains[k] = interval(loss[baseline] - loss[k])
    gains["over_raw"] = interval(loss["uncalibrated"] - loss["sync+one"])
    result = {
        "n_clips": len(loss),
        "n_original_votes": len(rows),
        "mse": loss.mean().to_dict(),
        "mae": mae.mean().to_dict(),
        "gain_ci": gains,
    }
    if random_groups:
        result["random_top4"] = top4(rows, pred)
    return result


def offsets(rows):
    # Same two audio and visual excerpts; crossing the assignment preserves
    # each unimodal input exactly. The positive condition is the original
    # track pairing. It may itself have temporal errors.
    d = rows.drop_duplicates("id")
    result = {}
    for name, x in [("all", d), ("perfect", d[(d.target == 2) & (d.n_labels >= 2)])]:
        entry = {"n": len(x)}
        for delta in [1, 2, 4, 8]:
            for k in [f"match{delta}", f"cos_match{delta}"]:
                z = x[k]
                entry[k] = {
                    "accuracy": float(((z > 0) + 0.5 * (z == 0)).mean()),
                    "margin": float(z.mean()),
                }
        result[name] = entry
    return result


def main():
    prompts = {x["uid"] for x in records("annotations.jsonl") if x["split"] == "train"}
    results = {}
    for label, file in [("8fps", "scores.jsonl"), ("native", "native.jsonl")]:
        if not Path(file).exists() or Path(file).stat().st_size == 0:
            continue
        feats = features(file)
        if len(feats) < 30:
            continue
        data = dataset(feats)
        eligible = data.drop_duplicates("id")
        r = {
            "correlations": {
                name: float(spearmanr(eligible.target, eligible[name]).statistic)
                for name in ["full", "short", "cos_full", "cos_short"]
            },
            "duration_s": [
                eligible.duration.min(),
                eligible.duration.median(),
                eligible.duration.max(),
            ],
            "all": compare(data, random_groups=True),
            "test_only": compare(data[data.split == "test"]),
            "unseen_prompts": compare(data[~data.uid.isin(prompts)]),
            "panel_on_peer_subset": compare(
                data[data.groupby("id").id.transform("size") > 1]
            ),
            "by_generator": compare(data, "model"),
            "original_peer": compare(dataset(feats, peer=True)),
            "offsets": offsets(data),
        }
        results[label] = r
    Path("matched.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
