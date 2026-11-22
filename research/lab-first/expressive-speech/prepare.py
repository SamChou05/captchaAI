"""Join published synthetic clips, anonymous votes and automatic judgments."""

import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = ["Angry", "Happy", "Sad", "Surprised", "Neutral", "Other", "Unclear"]
GPT = "gpt-4o-mini-tts"


def donor_split(d):
    """Split globally by participant ID with a fixed number of donors per block."""
    assigned = {}
    order = lambda uid: hashlib.sha256(("listener-2026-11:" + uid).encode()).digest()
    for _, rows in d.groupby(["Template", "Sample"]):
        workers = set(rows["Annotator ID"])
        assert len(workers) in (5, 17)
        goal = 3 if len(workers) == 5 else 9
        new = sorted(workers - set(assigned), key=order)
        required = goal - sum(assigned.get(k, False) for k in workers)
        assert 0 <= required <= len(new)
        for j, k in enumerate(new):
            assigned[k] = j < required
    return assigned


def listener_matrix(rows, names, column):
    labels = rows.pivot(index="key", columns="Annotator ID", values=column).loc[names]
    return labels.fillna(-1).to_numpy("int8"), list(labels.columns)


def records(path):
    records = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            assert r["key"] not in records
            records[r["key"]] = r["prob"]
    return records


def build(model):
    d = pd.read_csv("e5.csv")
    d["key"] = d.audio_path.str.removeprefix("data/task5_emotion/")
    assert d.shape[0] == 20205 and d.key.nunique() == 2880
    d = d.drop_duplicates(["key", "Annotator ID"])
    d["response"] = d.Annotation.map({c: i for i, c in enumerate(LABELS)})
    d["intended"] = d["Ground Truth"].map({c: i for i, c in enumerate(LABELS)})
    adverbs = d.key.str.split("/").str[-1].str.split("_").str[0]
    d["degree"] = adverbs.map({"slightly": 0, "very": 2, "extremely": 3}).fillna(1)
    keys = d.sort_values(
        ["Model", "Context", "intended", "Template", "degree", "Sample"]
    ).drop_duplicates("key")
    keys = keys[keys.Model.eq(model)] if model != "all" else keys
    assert (
        keys.groupby(["Model", "Context", "intended", "Template", "degree"])
        .size()
        .eq(3)
        .all()
    )
    names = keys.key.to_numpy(dtype=str)
    ids = donor_split(d)
    vote, workers = listener_matrix(d, names, "response")
    donor = np.array([ids[k] for k in workers])
    assert ((vote[:, donor] >= 0).sum(1) >= 2).all()
    assert ((vote[:, ~donor] >= 0).sum(1) >= 1).all()
    out = dict(
        id=names,
        model=keys.Model.to_numpy(str),
        sentence=keys.Context.to_numpy(str),
        degree=keys.degree.to_numpy("int8"),
        template=keys.Template.to_numpy("int8"),
        sample=keys.Sample.to_numpy("int8"),
        intent=keys.intended.to_numpy("int8"),
        votes=vote,
        donors=donor,
    )
    intensity = pd.read_csv("e1.csv")
    intensity["key"] = intensity.audio_path.str.removeprefix("data/task1_adv_degree/")
    intensity = intensity[~intensity["Annotator ID"].isin(workers)].drop_duplicates(
        ["key", "Annotator ID"]
    )
    intensity["response"] = pd.to_numeric(
        intensity.Annotation.str[0], errors="coerce"
    ).fillna(0)
    out["intensity"], _ = listener_matrix(intensity, names, "response")
    features = []
    probs = []
    duration = []
    for name in names:
        with np.load(Path("emotion") / (name.replace("/", "^") + ".npz")) as val:
            features.append(val["embedding"])
            probs.append(val["p"])
            duration.append(float(val["duration"]))
    out["features"] = np.stack(features)
    out["emotion2vec"] = np.stack(probs)
    out["duration"] = np.array(duration)
    for tag in ["gemma", "qwen"]:
        probs = records(tag + ".jsonl")
        if set(names) <= set(probs):
            out[tag] = np.stack([probs[k] for k in names])
    if model == GPT and Path("voice").is_dir():
        enc = [
            np.load("voice/category-" + name.replace("/", "^") + ".npz")
            for name in names
        ]
        out["vc_features"] = np.stack([x["embedding"] for x in enc])
        out["vc_scores"] = np.stack([x["scores"] for x in enc])
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    label = GPT if name == "gpt" else name
    np.savez_compressed(name + ".npz", **build(label))
