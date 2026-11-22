"""Measure the value of 48 labeled visual examples for a blinded model reader."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt import OLD, metrics, model_inputs, outcomes


def read(directory):
    key = json.loads((directory / "key.json").read_text())
    files = {}
    for arm in ["a", "b"]:
        with (directory / arm / "answers.csv").open() as f:
            files[arm] = {
                item: np.array(vals, int) / 100 for item, *vals in csv.reader(f)
            }
        assert len(files[arm]) == 239
    results = {}
    for entry in key["keys"]:
        received = entry["human_arm"]
        automatic = "b" if received == "a" else "a"
        for code, value in entry["items"].items():
            assert value not in results
            results[value] = (files[received][code], files[automatic][code])
    return key["fit_ids"], results


def process(d, fit_ids, scores):
    keep = ~np.isin(d["generator"], OLD)
    d = {k: v[keep] for k, v in d.items()}
    workers = ~np.isin(d["workers"], fit_ids)
    assert workers.any(axis=1).all()
    _, _, arms = model_inputs(d)
    pred = np.array([scores[x] for x in d["id"]])
    assert np.allclose(pred.sum(axis=2), 1) and pred.min() >= 0
    arms["human_examples"] = pred[:, 0]
    arms["automatic_examples"] = pred[:, 1]
    out = {}
    for g in np.unique(d["generator"]):
        item = defaultdict(list)
        for f in np.unique(d["family"]):
            ids = np.where((d["generator"] == g) & (d["family"] == f))[0]
            expect = outcomes(d, workers, ids)
            for k, v in arms.items():
                item[k].append(metrics(v[ids], d["target"][ids], *expect))
        out[g] = {k: np.array(v) for k, v in item.items()}
    out["all"] = {k: np.mean([v[k] for v in out.values()], axis=0) for k in arms}
    return out


def describe(items):
    draw = np.random.default_rng(124).integers(8, size=(5000, 8))
    names = ["rater", "brier", "best5", "key_match", "key_coverage", "human_key"]
    results = {}
    for g, item in items.items():

        def summarize(families):
            v = families.mean(0)
            v[[3, 5]] /= v[4]
            return dict(zip(names, v))

        summary = {k: summarize(x) for k, x in item.items()}
        delta = {}
        for key, vals in item.items():
            if key == "human_examples":
                continue
            diff = (item["human_examples"] - vals)[:, :3]
            bounds = np.percentile(diff[draw].mean(1), [2.5, 97.5], axis=0)
            delta[key] = dict(
                zip(names[:3], np.vstack([diff.mean(0), bounds]).T.tolist())
            )
        results[g] = {"scores": summary, "differences": delta}
    return results


if __name__ == "__main__":
    with np.load(sys.argv[1]) as file:
        d = dict(file)
    ids, scores = read(Path(sys.argv[2]))
    print(json.dumps(describe(process(d, ids, scores)), indent=2))
