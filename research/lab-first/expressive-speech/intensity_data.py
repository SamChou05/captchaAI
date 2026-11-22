"""Join GPT synthetic intensity clips with ratings from disjoint listener panels."""

import numpy as np
import pandas as pd
from pathlib import Path
from prepare import listener_matrix, records, GPT, LABELS


def split(v):
    # Balance donors and evaluation listeners by the assignment pattern, labels unused.
    eligible = np.unique(v >= 0, axis=0).astype(float)
    n = eligible.sum(1)
    rng = np.random.default_rng(4434)
    best = None
    quality = np.inf
    for _ in range(24):
        candidate = rng.random((1024, v.shape[1])) < 0.5
        count = candidate @ eligible.T
        bad = ((count < 1) | (count == n)).sum(1)
        imbalance = ((count - 0.5 * n) ** 2 / n).mean(1)
        objective = bad * 100 + imbalance
        j = np.argmin(objective)
        if objective[j] < quality:
            best = candidate[j]
            quality = objective[j]
    assert quality < 100
    return best


def load():
    d = pd.read_csv("e2.csv")
    d = d[d.Model == GPT].copy()
    d["key"] = d.audio_path.str.removeprefix("data/task2_emotion_intensity/")
    d = d.drop_duplicates(["key", "Annotator ID"])
    d["intended"] = (
        d.key.str.split("/")
        .str[-2]
        .str.capitalize()
        .map({x: i for i, x in enumerate(LABELS)})
    )
    d["goal"] = d["Ground Truth"].str[0].astype(int) - 1
    d["response"] = (
        pd.to_numeric(d.Annotation.str[0], errors="coerce").fillna(6).astype(int) - 1
    )
    keys = d.sort_values(
        ["Context", "intended", "Template", "goal", "Sample"]
    ).drop_duplicates("key")
    assert len(keys) == 720
    assert keys.groupby(["Context", "intended", "Template", "goal"]).size().eq(3).all()
    names = keys.key.to_numpy(dtype=str)
    vote, workers = listener_matrix(d, names, "response")
    donors = split(vote)
    out = dict(
        id=names,
        model=keys.Model.to_numpy(str),
        sentence=keys.Context.to_numpy(str),
        degree=keys.goal.to_numpy("int8"),
        template=keys.Template.to_numpy("int8"),
        sample=keys.Sample.to_numpy("int8"),
        intent=keys.intended.to_numpy("int8"),
        votes=vote,
        donors=donors,
    )
    v = np.sum(vote >= 0, axis=1)
    out["dense"] = v >= 20
    return out


def build():
    out = load()
    hidden = []
    emotion = []
    duration = []
    for name in out["id"]:
        with np.load(Path("emotion") / (name.replace("/", "^") + ".npz")) as x:
            hidden.append(x["embedding"])
            emotion.append(x["p"])
            duration.append(float(x["duration"]))
    out.update(
        features=np.stack(hidden),
        emotion2vec=np.stack(emotion),
        duration=np.array(duration),
    )
    for tag in ["gemma", "qwen"]:
        probs = records(tag + ".jsonl")
        if set(out["id"]) <= set(probs):
            out[tag] = np.stack([probs[k] for k in out["id"]])
    if not Path("../voice").exists():
        return out
    vc = [
        np.load("../voice/intensity-" + name.replace("/", "^") + ".npz")
        for name in out["id"]
    ]
    out["vc_features"] = np.stack([x["embedding"] for x in vc])
    out["vc_scores"] = np.stack([x["scores"] for x in vc])
    return out


if __name__ == "__main__":
    np.savez_compressed("intensity.npz", **build())
