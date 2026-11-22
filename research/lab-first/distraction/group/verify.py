"""Check IDs, study boundaries, and optionally regenerate every numerical result."""

import json
import sys
from pathlib import Path

import numpy as np

import automatic
import conditional
import gate
import matched
import primary
import swap
from autopacket import records
from inputs import Data
from packet import rows
from ranker import folds
from teachers import read


def load(name):
    return json.loads(Path(name + ".json").read_text())


def audit():
    for name, people in rows():
        assert load(name) == people
        responses = read(name)
        ids = {x["id"] for x in people}
        assert ids == set(responses["codex"]) and ids.issubset(responses["qwen"])
        assert len(ids) == len(people)
        assert all(np.isfinite(responses["qwen"][i][0]).all() for i in ids)
    assert load("automatic") == records()
    data = Data()
    for i in data.eval:
        t = data.target[i]
        assert not np.any(t.primary & t.secondary)
        assert not np.any(t.strict & ~t.secondary)
        assert not np.any(data.valid[i] & data.seg["user"][i])
    for k, ix in enumerate(folds(data, 100)):
        assert ix.shape == (100, 128)
        assert all(len(set(v)) == 128 for v in ix)
        assert all(
            data.fold[p] != k for p in data.m["id"][data.training[np.unique(ix)]]
        )
    j = load("primary")
    assert len(data.eval) == j["metadata"]["nonempty"]
    assert (
        sum(data.target[i].secondary.any() for i in data.eval)
        == j["metadata"]["eligible"]
    )
    assert (
        sum(data.target[i].strict.any() for i in data.eval) == j["metadata"]["strict"]
    )
    for name in ("new_photo", "historical"):
        for target in automatic.NAMES:
            methods = load("frozen")[name][target]
            for key in automatic.KEYS:
                assert (
                    automatic.decide(key, methods["dev_scores"])
                    == methods["comparators"][key]["name"]
                )
    for confirmation in (False, True):
        src = automatic.records(confirmation)
        key = "replication" if confirmation else "discovery"
        results = load("auto-results")[key]
        assert automatic.describe(src, [3]) == results["data"]
    print(
        "Verified packets, exclusions, target counts, paid-label budget, held-out folds and comparator choices."
    )


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            same(v, b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, (int, float)):
        assert np.isclose(a, b, rtol=1e-7, atol=1e-8), (a, b)
    else:
        assert a == b


if __name__ == "__main__":
    audit()
    if "--rerun" in sys.argv:
        for name, fn in [
            ("primary", primary.run),
            ("swap", swap.run),
            ("gate", gate.run),
            ("conditional", conditional.run),
            ("frozen", automatic.select),
            ("auto-results", lambda: automatic.run(load("frozen"))),
            ("matched", matched.run),
        ]:
            same(load(name), fn())
            print("Recomputed", name, flush=True)
