"""Save compact per-case statistics in place of large trajectories, weights, or features."""

import json

import numpy as np

from calibrate import data, reference, score, terms_for
from synth import OUT, items

LAYOUTS = ("german", "azerty", "spanish", "russian", "russian_full", "russian_extra")


def pack(layout, w):
    test = np.load(OUT / f"{layout}_test.npz")
    labels = test["label"]
    rows, _ = items(layout)
    raw = [rows[i] for i in test["ids"]]
    words, freq = terms_for(layout)
    assert [r["word"] for r in raw] == [words[lbl] for lbl in labels]
    sourceids = np.array([r["id"] for r in raw])
    if layout.startswith("russian"):
        clusters = labels
    else:
        clusters = np.unique([r["session"] for r in raw], return_inverse=True)[1]
    store = {
        "source_id": sourceids,
        "cluster": clusters,
        "label": labels,
        "short": np.array([len(words[i]) <= 6 for i in labels]),
        "rare": freq[labels] < 4,
        "ms": np.array([r["ms"] for r in raw]),
    }
    store["rate_ideal"] = score(data(layout, "ideal"), w)
    training = "russian" if layout == "russian_extra" else layout
    train_rows = items(training)[0] if training != layout else rows
    subset = np.load(OUT / f"{training}_human.npz")["ids"]
    assert {train_rows[i]["word"] for i in subset}.isdisjoint(r["word"] for r in raw)
    store["train_id"] = np.array([train_rows[i]["id"] for i in subset])
    info = {}
    if not layout.startswith("russian"):
        info["training_sessions"] = len({rows[j]["session"] for j in subset})
        first = np.load(OUT / f"{layout}_first.npz")["ids"]
        assert all(rows[i]["first"] for i in first)
        found = score(data(layout, "first"), w)
        info["earliest"] = {
            "n": len(first),
            "correct": int(found[:, 0].sum()),
            "median_ms": float(np.median([rows[i]["ms"] for i in first])),
        }
    for kind in ("calibration", "adapter", "gate"):
        path = OUT / f"{layout}_{kind}.npz"
        if not path.exists():
            continue
        s = np.load(path)
        for key in s:
            if key == "metadata":
                info.update(json.loads(str(s[key])))
            elif key == "reference":
                store["rate_reference"] = s[key].mean(axis=0)
            else:
                store["rate_" + kind + "_" + key] = s[key].mean(axis=0)
    store["meta"] = json.dumps(info)
    return {layout + "::" + k: v for k, v in store.items()}


if __name__ == "__main__":
    values = {}
    w = reference()
    for l in LAYOUTS:
        values.update(pack(l, w))
    np.savez_compressed("scores.npz", **values)
