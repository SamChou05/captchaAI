import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit


def read(path):
    return json.loads(Path(path).read_text())


def readers(items):
    size = len(items)
    ix = {r["id"]: i for i, r in enumerate(items)}
    mapping = read("mapping.json")
    answers = {}
    for label in ["one", "two"]:
        path = Path("blind", label, "answers.csv")
        if not path.exists():
            continue
        with path.open() as f:
            rows = list(csv.reader(f))
        if len(rows) != 38:
            continue
        assert len({r[0] for r in rows}) == 38
        first = np.full(size, np.nan)
        force = first.copy()
        for code, start, last in rows:
            assert start in "ABT" and last in "AB" and start in ("T", last)
            info = mapping[label][code]
            pick = 1 if info["order"][last == "B"] == "mark" else -1
            first[ix[info["id"]]] = pick if start != "T" else 0
            force[ix[info["id"]]] = pick
        answers[label] = (first, force)
    if len(answers) == 2:
        # First reader has no study-design exposure, so use it for the overlap.
        combined = tuple(
            np.where(np.isfinite(x), x, y)
            for x, y in zip(answers["one"], answers["two"])
        )
        answers["combined"] = combined
    return answers


def load():
    rows = read("items.json")
    u = np.array([[p["usable"] for p in row["labels"]] for row in rows])
    h = np.array([row["pref"] for row in rows])
    site = np.array([row["site"] for row in rows])
    lookup = {
        (r["id"], r["kind"]): r["logprobs"]
        for r in map(json.loads, Path("vision.jsonl").read_text().splitlines())
    }
    vision = {}

    def q(kind):
        raw = np.array([lookup[r["id"], kind] for r in rows])
        return raw[:, 0] - raw[:, 1]

    for suffix in ["", "_source"]:
        if all(
            (r["id"], k + suffix) in lookup for r in rows for k in ["direct", "mark"]
        ):
            vision["qwen" + suffix] = expit(
                np.column_stack([q(k + suffix) for k in ["direct", "mark"]])
            )
    dino = read("dino.json")
    dom = {(r["id"], r["kind"]): r for r in read("dom.json")}
    for r in rows:
        for kind, features in zip(["direct", "mark"], r["features"]):
            features.update(dino[r["id"] + ":" + kind])
            data = dom[(r["id"], kind)]
            for k in ["native", "semantic", "markup", "text", "tree", "value"]:
                features["dom_" + k] = int(data.get(k, False))
            features["operator_mark"] = int(kind == "mark")
    metrics = {
        key: np.array([[val[key] for val in r["features"]] for r in rows])
        for key in rows[0]["features"][0]
    }
    metrics.update(vision)
    for label, keys in [
        ("qwen_pair", ["pair"]),
        ("qwen_pair_both", ["pair", "reverse"]),
    ]:
        a = expit(np.mean([q(k) for k in keys], axis=0))
        metrics[label] = np.stack([a, 1 - a], axis=1)
    metrics["compound"] = (
        metrics["state_change"] + metrics["delta_area_overlap"] + metrics["ocr_delta"]
    ) / 3
    return u, h, site, metrics, readers(rows)
