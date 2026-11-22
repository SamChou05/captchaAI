"""Compare pose predictions from identical template objects with different source labels."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from template import interval


def read(path):
    return json.loads(path.read_text())


def load_votes(folder, expected):
    with (folder / "answers.csv").open() as f:
        rows = list(csv.reader(f))
    ids = [k for k, _ in rows]
    assert ids == expected, [(i, j) for i, j in zip(ids, expected) if i != j]
    return {k: int(c) for k, c in rows}


def prepare(test, packet, blind, templates):
    order = read(blind / "order.json")
    models = {name: load_votes(blind / name, order) for name in ["p", "q"]}
    assignments = read(blind / "assignment.json")
    keys = test["id"]
    human = []
    auto = []
    changed = []
    for i, category in zip(keys, test["category"]):
        arm = assignments[category]
        side = arm["curated_arm"]
        other = "p" if side == "q" else "q"
        human.append(models[side][i])
        auto.append(models[other][i])
        changed.append(arm["curated"] != arm["automatic"])
    test["curated_template"] = np.array(human)
    test["automatic_template"] = np.array(auto)
    test["different"] = np.array(changed)
    duplicate = read(packet / "shares_template_creator.json")
    test["same_creator"] = np.array([duplicate[k] for k in keys])
    refs = read(packet / "template_manifest.json")
    source = read(packet / "template_provenance.json")
    lookup = {r["category"]: i for i, r in enumerate(refs)}
    with np.load(templates) as file:
        x = file["features"]
        assert np.array_equal([r["id"] for r in refs], file["id"])
    for key in ["curated", "automatic"]:
        pred = []
        for c, points, features in zip(test["category"], test["order"], test["x"]):
            idx = lookup[c]
            r = refs[idx]
            pos = assignments[c][key]
            angle = np.array(source[r["id"]]["view_order"])
            rel = (points[None, :] - points[:, None]) % 4
            ref_pos = np.argsort(angle)[(angle[pos] + rel) % 4]
            value = (x[idx, ref_pos] * features[None, :, :]).sum(axis=(1, 2))
            pred.append(value.argmax())
        test["dino_" + key] = np.array(pred)
    return test


def scores(d, keep):
    category = d["category"][keep]
    ref = d["curated"][keep]
    success = (d["curated_template"][keep] == ref).astype(float)
    result = {}
    for tag in [
        "codex",
        "orient",
        "joint",
        "template",
        "curated_template",
        "automatic_template",
        "dino_curated",
        "dino_automatic",
    ]:
        hit = d[tag][keep] == ref
        result[tag] = {
            "hits": int(sum(hit)),
            "curated_template_gain": interval(success - hit, category),
        }
    return {
        "images": len(category),
        "categories": len(np.unique(category)),
        "scores": result,
    }


def evaluate(d):
    return {
        "all": scores(d, np.ones(len(d["curated"]), bool)),
        "same": scores(d, ~d["different"]),
        "changed": scores(d, d["different"]),
        "distinct_creators": scores(d, ~d["same_creator"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--blind", type=Path)
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--save", type=Path)
    arg = parser.parse_args()
    with np.load(arg.input) as file:
        d = dict(file)
    if arg.packet:
        d = prepare(d, arg.packet, arg.blind, arg.templates)
        np.savez_compressed(arg.save, **d)
    print(json.dumps(evaluate(d), indent=2))
