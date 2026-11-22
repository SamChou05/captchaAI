"""Independently enumerate actual panel members to check the aggregate formulas."""

import csv
import json
from collections import Counter
from itertools import permutations

import numpy as np

from evaluate import ROOT, extra_loss, load, predict, take, triage_rows, weight
from replicate import votes
from train import VIS, key, read
from transfer import STACK


def verify_items(d):
    original = read(ROOT / "items.jsonl")
    with (ROOT / "data/tap.csv").open() as f:
        raw = list(csv.DictReader(f))
    assert len(set(d["keys"])) == len(raw) == len(original) == 18667
    assert list(d["keys"]) == [key(r) for r in raw]
    assert np.array_equal(d["n"], [int(r["raters_marked_tappable"]) for r in raw])
    assert np.array_equal(d["n"] < 3, [int(r["label"]) for r in raw])
    assert Counter(d["split"]) == {"train": 14781, "eval": 1857, "test": 2029}
    for split in ["train", "eval", "test"]:
        for col in ("app", "img_id"):
            ids = d[col]
            left = d["split"] == split
            assert not set(ids[left]) & set(ids[~left])
    test = take(d, d["split"] == "test")
    assert len(set(test["app"])) == 230 and len(set(test["img_id"])) == 342
    assert test["c"].sum() == 1228
    assert np.sum((test["n"] < 3) & test["c"]) == 100
    assert np.sum((test["n"] >= 3) & ~test["c"]) == 236
    assert not np.any(~d["c"] & d["ancestor_clickable"])
    src = {r["key"]: r for r in read(VIS / "qwen.jsonl")}
    used = np.isfinite(d["qwen"])
    assert Counter(d["split"][used]) == {"train": 1600, "eval": 500, "test": 2029}
    assert np.allclose([src[k]["qwen_p"] for k in d["keys"][used]], d["qwen_raw"][used])
    for name in ("dino", "hierarchy"):
        assert np.isfinite(d[name]).all()
    pilot = set(d["keys"][np.isfinite(d["codex"])])
    replica = votes()
    assert len(pilot) == 320 and len(replica) == 800 and not pilot.intersection(replica)
    assert Counter(d["split"][np.isin(d["keys"], list(replica))]) == {
        "eval": 200,
        "test": 600,
    }


def calibration(d):
    cal = d["split"] == "eval"
    test = d["split"] == "test"
    p = predict(d, STACK, cal)
    w = weight(d, p, cal, "human")
    # Replace all held-out counts. Automatic prediction and weight must be identical.
    mutated = d.copy()
    mutated["n"] = np.where(test, 5 - d["n"], d["n"])
    mutated["m"] = mutated["n"] / 5
    np.testing.assert_array_equal(p, predict(mutated, STACK, cal))
    assert weight(mutated, p, cal, "human") == w
    # Closed-form optimum from finite-panel moments on the validation items.
    pc = p[cal]
    m = d["m"][cal]
    brier = np.mean(m * (1 - pc) ** 2 + (1 - m) * pc**2)
    expected = np.clip(1 - 1.25 * np.mean(m * (1 - m)) / brier, 0, 1)
    np.testing.assert_allclose(w, expected)
    return take(d, test), p[test], w


def panel(k):
    return [1] * k + [0] * (5 - k)


def enumerate_pairs(d, p, w):
    new = extra_loss(d, p, w, "human")
    bs = []
    counts = []
    for k, q in zip(d["n"], p, strict=True):
        errors = []
        hits = []
        for first, second in permutations(panel(k), 2):
            prediction = (1 - w) * q + w * first
            errors.append((prediction - second) ** 2)
            hits.append((prediction >= 0.5) == second)
        assert len(errors) == 20
        bs.append(np.mean(errors))
        counts.append(np.sum(hits))
    np.testing.assert_allclose(bs, new["brier"])
    np.testing.assert_allclose(np.array(counts) / 20, new["accuracy"])
    report = json.loads((ROOT / "results.json").read_text())["modern"]["overall"][
        "human"
    ]
    assert int(sum(counts)) == report["accuracy"]["ordered_pairs"][1]
    np.testing.assert_allclose(np.mean(bs), report["brier"]["after"])


def enumerate_triage(d, p, w):
    where = {k: i for i, k in enumerate(d["keys"])}
    for cat, expected in [("clickable", 293), ("static", 209), ("either", 338)]:
        records = triage_rows(d, p, w, "human", cat)
        assert records == read(ROOT / f"triage_{cat}.jsonl")
        assert len(records) == expected
        for r in records:
            i, j = where[r["leader"]], where[r["runner_up"]]
            assert i != j and d["img_id"][i] == d["img_id"][j]
            secondary = panel(d["n"][j])
            score = 0
            for first, second in permutations(panel(d["n"][i]), 2):
                pri = (1 - w) * p[i] + w * first
                risk = abs(d["c"][i] - pri)
                other = abs(d["c"][j] - p[j])
                if risk < other:
                    score += sum(third != d["c"][j] for third in secondary)
                else:
                    score += 5 * int(second != d["c"][i])
            np.testing.assert_allclose(score / 100, r["assisted"])


if __name__ == "__main__":
    d = load()
    verify_items(d)
    args = calibration(take(d, np.isfinite(d["qwen"])))
    enumerate_pairs(*args)
    enumerate_triage(*args)
    print(
        "Validated the original counts/splits, 4129 Qwen items, 1120 blind labels, calibration independence, 40580 ordered pairs and all triage branches."
    )
