"""Join individual rating histograms and model scores in the pinned clip order."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def grouping(rows):
    names = [" ".join(r["prompt"].casefold().split()) for r in rows]
    order = sorted(
        set(names), key=lambda t: hashlib.sha256(("fold|" + t).encode()).digest()
    )
    group = np.array([order.index(p) for p in names])
    folds = np.zeros(len(group), dtype=int)
    sizes = np.zeros(5, dtype=int)
    for g in sorted(range(len(order)), key=lambda j: -np.sum(group == j)):
        f = np.argmin(sizes)
        folds[group == g] = f
        sizes[f] += np.sum(group == g)
    assert np.all(sizes == 36)
    return group, folds


def kernel(vals):
    blocks = np.split(vals, 3, axis=1)
    z = np.column_stack(
        [v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8) for v in blocks]
    )
    return z @ z.T / 3


def assemble():
    items = [r for r in read("manifest.jsonl") if r["id"] not in ("147", "150")]
    ids = [r["id"] for r in items]
    assert len(ids) == len(set(ids)) == 180
    group, fold = grouping(items)
    counts = {r["id"]: r["counts"] for r in read("counts.jsonl")}
    data = {
        "ids": ids,
        "groups": group,
        "folds": fold,
        "counts": np.stack([counts[i] for i in ids]),
    }
    with np.load("dino.npz") as dino:
        assert np.array_equal(ids, dino["id"])
        data["dino"] = kernel(dino["feature"])
    scores = {}
    mapping = json.loads(Path("pkey.json").read_text())
    with Path("prompt/answers.csv").open() as f:
        preds = {mapping[int(i) - 1]: (int(p), int(c)) for i, p, c in csv.reader(f)}
    scores["prompt_only"], scores["premise"] = np.asarray([preds[i] for i in ids]).T
    for method in ("qwen", "codex"):
        for mode in ("full", "short"):
            key = f"{method}_{mode}"
            path = Path(f"controls/{key}.jsonl")
            if path.exists():
                values = {r["id"]: r["score"] for r in read(path)}
            elif (
                method == "codex"
                and (path := Path(f"controls/packet_{mode}/answers.csv")).exists()
            ):
                ids_map = json.loads(Path(f"controls/key_{mode}.json").read_text())
                with path.open() as f:
                    values = {ids_map[i]: int(x) for i, x in csv.reader(f)}
            else:
                continue
            if set(values) >= set(ids):
                scores[key] = [values[i] for i in ids]
    for path, frames in [("ppe/short.jsonl", 16), ("ppe/predictions.jsonl", 64)]:
        if Path(path).exists():
            values = {r["id"]: -r["bad_logit"] for r in read(path)}
            if set(values) >= set(ids):
                scores["ppe"] = [values[i] for i in ids]
                data["ppe_frames"] = frames
    pp = [Path("controls/phyprobe") / (uid + ".npz") for uid in ids]
    if all(path.exists() for path in pp):
        feats = []
        pred = []
        for path in pp:
            with np.load(path) as f:
                assert len(f["indices"]) == 4 and int(f["size"]) == 480
                pred.append(-float(f["raw"]))
                feats.append(f["features"])
        data["pe"] = kernel(np.stack(feats))
        scores["phyprobe"] = pred
    data["rating_names"] = np.array(list(scores))
    data["ratings"] = np.column_stack(list(scores.values()))
    print(len(ids), data["counts"].sum(), list(scores))
    return data


if __name__ == "__main__":
    target = Path("temp.npz")
    np.savez_compressed(target, **assemble())
    target.replace("dataset.npz")
