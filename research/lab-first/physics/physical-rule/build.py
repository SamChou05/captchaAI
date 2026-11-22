"""Assemble scores and a compact visual kernel for the frozen cohort."""

import csv
import json
from pathlib import Path

import numpy as np


def records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def unit_kernel(x):
    x = x.astype(float)
    # Match total variance across mean, std and max pooling, unit-normalizing each.
    parts = np.split(x, 3, axis=1)
    vs = [b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9) for b in parts]
    x = np.column_stack(vs) / np.sqrt(3)
    return x @ x.T


def join(rows, ids, key):
    table = {r["id"]: r[key] for r in rows}
    assert len(table) == len(rows)
    return np.array([table.get(x, np.nan) for x in ids])


def codes(labels):
    return np.eye(3)[["YN?".index(y) for y in labels]]


def reader(folder, ids):
    mapping = json.loads((folder / "reader_map.json").read_text())
    rows = []
    for name, keys in mapping.items():
        fn = folder / "packets" / name / "answers.csv"
        if not fn.exists():
            return {}
        with fn.open() as f:
            for uid, ans, pc in csv.reader(f):
                assert pc in "12345"
                rows.append({"id": keys[uid], "rule": ans, "pc": int(pc)})
    if len(rows) < len(ids):
        return {}
    return {
        "codex_rule": codes(join(rows, ids, "rule")),
        "codex_pc": join(rows, ids, "pc"),
    }


def build():
    folder = Path("data")
    rows = records(folder / "manifest.jsonl")
    ids = [r["id"] for r in rows]
    data = {k: np.array([r[k] for r in rows]) for k in ["id", "split", "generator"]}
    data["pair"] = np.array([r["pair"] or "" for r in rows])
    data["human_pc"] = np.array([float(r["pc"]) for r in rows])
    data["human_rule"] = codes([r["rule_label"] for r in rows])
    data["published_pc"] = join(
        records(Path("specialist/published_pc.jsonl")), ids, "pc_pred"
    )
    specialist = Path("specialist/predictions.jsonl")
    if specialist.exists():
        items = [row for row in records(specialist) if row["split"] == "test"]
        if len(items) == 192:
            data["official_pc"] = join(items, ids, "pc_mean")
            data["official_rule"] = np.column_stack(
                [join(items, ids, k) for k in ["p_yes", "p_no", "p_unknown"]]
            )
    for variant in ("rule", "pc", "still"):
        path = Path(f"qwen_{variant}.jsonl")
        if path.exists():
            pred = records(path)
            if len(pred) == len(ids):
                scores = join(pred, ids, "p")
                assert np.allclose(scores.sum(axis=1), 1)
                if variant == "pc":
                    data["qwen_pc_dist"] = scores
                    data["qwen_pc"] = scores @ np.arange(1, 6)
                else:
                    data["qwen_" + variant] = scores
    data.update(reader(folder, ids))
    if Path("dino.npz").exists():
        h = np.load("dino.npz")
        assert np.array_equal(h["id"], ids)
        data["dino"] = unit_kernel(h["feature"])
    files = [Path("pp") / (i + ".npz") for i in ids]
    if all(f.is_file() for f in files):
        latent = []
        score = []
        for file in files:
            with np.load(file) as v:
                assert v["size"] == 224 and len(v["indices"]) == 8
                latent.append(v["features"])
                score.append(-float(v["raw"]))
        data["phyprobe"] = np.array(score)
        data["pe"] = unit_kernel(np.stack(latent))
    np.savez_compressed("study.npz", **data)
    print(list(data))


if __name__ == "__main__":
    build()
