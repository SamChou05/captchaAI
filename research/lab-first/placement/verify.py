"""Replay selection and learning from the frozen public identifiers and model outputs."""

import argparse
import subprocess
import sys
from collections import Counter

import numpy as np

from analyze import read
from assets import ROOT
from sample import choices, load, train_selection


def main(sources):
    cases = {}
    for name, k in (("train", 64), ("test", 132), ("singles", 64)):
        tasks = load(name)
        cases[name] = tasks
        assert len(tasks) == k
        p = read(name + "_qwen.jsonl")
        x = read(name + "_specialist.jsonl")
        assert len(p) == k
        ids = [t["id"] for row in tasks for t in row]
        assert {r["id"] for r in x} == set(ids) and len(x) == len(ids) == len(set(ids))
        assert {tuple(t["id"] for t in row) for row in tasks} == {
            tuple(r["items"]) for r in p
        }
        for row in tasks:
            for r in row:
                assert r["name"].endswith("_" + str(r["label"]) + ".jpg")
            if len(row) == 2:
                a, b = row
                assert all(a[key] == b[key] for key in ("fg", "bg", "cat"))
                assert a["box"][2:] == b["box"][2:] and a["box"][:2] != b["box"][:2]
                assert sorted([a["label"], b["label"]]) == [0, 1]
            else:
                assert name == "singles"
        for a in p:
            assert len(a["binary"]) == len(a["items"])
            assert len(a["paired"]) == (0 if name == "singles" else 2)
            for v in a["binary"] + a["paired"]:
                assert len(v) == 3 and np.isfinite(v).all() and 0 <= v[2] <= 1
    gemma = read("gemma.jsonl")
    assert len(gemma) == 132 and {r["id"] for r in gemma} == {
        r["id"] for r, _ in cases["test"]
    }
    print("Gemma responses", Counter(x["response"] for x in gemma), flush=True)
    for key in ["bg", "fg"]:
        test = {a[key] for a, b in cases["test"]}
        for name in ["train", "singles"]:
            train = {p[0][key] for p in cases[name]}
            assert train.isdisjoint(test) and len(train) == 64
    # Independent integer count using only the original labels and y coordinates.
    bottom = sum(max(row, key=lambda r: r["box"][1])["label"] for row in cases["test"])
    assert bottom == 110
    lookup = {r["id"]: r["sopa_raw"] for r in read("test_specialist.jsonl")}
    assert (
        sum(max(row, key=lambda r: lookup[r["id"]])["label"] for row in cases["test"])
        == 121
    )
    scripts = ["analyze", "train", "adapt"]
    if sources:
        a, b = train_selection()
        k, stats = choices("test")
        print("unconditional pair statistics", stats, flush=True)
        assert cases == {"test": k, "train": a, "singles": b}
        scripts.append("audit")
    for name in scripts:
        subprocess.run(
            [sys.executable, name + ".py", "--check"],
            stdout=subprocess.DEVNULL,
            check=True,
            cwd=ROOT,
        )
        print("reproduced", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", action="store_true")
    main(parser.parse_args().sources)
