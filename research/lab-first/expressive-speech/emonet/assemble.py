"""Assemble original independent expert grades and matched automatic outputs."""

import numpy as np
import json
from pathlib import Path


def load():
    rows = json.load(open("metadata.json"))
    d = {
        k: np.array([r[k] for r in rows])
        for k in ["uid", "case", "label", "head", "duration", "specialist", "stem"]
    }
    d["human"] = np.array(
        [[r["scores"].get(f"human-{i}", -1) for i in range(1, 7)] for r in rows]
    )
    d["donor"] = np.array([True] * 3 + [False] * 3)
    for k in ["gemma", "qwen"]:
        name = Path(k + ".jsonl")
        if name.exists():
            raw = {v["case"]: v["p"] for v in map(json.loads, name.open())}
            if set(d["case"]) == set(raw):
                d[k] = np.stack([raw[ix] for ix in d["case"]])
    enc = [np.load(f"../voice/short-{int(i)}.npz") for i in d["case"]]
    scores = [x["scores"][0] for x in enc]
    assert np.corrcoef(d["specialist"], scores)[0, 1] > 0.999
    d["features"] = np.stack([x["embedding"] for x in enc])
    return d


def history(d):
    import pyarrow.parquet as p

    rows = p.read_table("emonet_labels.parquet").to_pylist()
    pred = np.load("emonet_pred_target.npy")
    labels = set(d["label"])
    stems = set(d["stem"])
    hist = []
    for r, score in zip(rows, pred):
        if (
            r["label"] not in labels
            or r["duration_sec"] <= 3
            or r["audio_path"].split("_")[0] in stems
        ):
            continue
        y = json.loads(r["ratings"])
        votes = [y.get(f"human-{i}", -1) for i in range(1, 7)]
        hist.append([r["label"], r["duration_sec"], score, votes])
    for j, k in enumerate(["label", "duration", "specialist", "human"]):
        d["long_" + k] = np.array([r[j] for r in hist])
    return d


if __name__ == "__main__":
    s = history(load())
    np.savez_compressed("short.npz", **s)
