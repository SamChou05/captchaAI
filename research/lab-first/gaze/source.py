"""Read the instructed targets, observed choices and published model outputs."""

import csv
import hashlib
import os
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(os.getenv("GAZE_CACHE", "/private/tmp/lab-first/gaze")).resolve()
SRC = ROOT / "sources"
HEAD = "ed9a25591d31de4994f0ecbe3e6490e007493423"
BASE = "https://raw.githubusercontent.com/zoryzhang/referential-gaze/" + HEAD + "/"
FILES = {
    "default.csv": "stimuli_1766691418.csv",
    "result.csv": "result_1771518084_20251124F_20260220F_20251123_20251124.csv",
}
HASHES = {
    "result.csv": "6fc8e0c36dd7edd7ab89ca41229781e532fe108bea6c7fa006436a61f1844299",
    "default.csv": "91798fae8c11a0ac90e9d7ddbd9fa730b6096a217d2f53ca9cb9947199ce790d",
}


def ensure_sources():
    import io
    from zipfile import ZipFile

    SRC.mkdir(parents=True, exist_ok=True)
    missing = [
        name
        for name, sha in HASHES.items()
        if not (SRC / name).exists()
        or hashlib.sha256((SRC / name).read_bytes()).hexdigest() != sha
    ]
    if missing:
        url = f"https://codeload.github.com/zoryzhang/referential-gaze/zip/{HEAD}"
        with urlopen(url, timeout=120) as r:
            archive = ZipFile(io.BytesIO(r.read()))
        for name in missing:
            data = archive.read(f"referential-gaze-{HEAD}/" + FILES[name])
            if hashlib.sha256(data).hexdigest() != HASHES[name]:
                raise ValueError(f"Unexpected source hash for {name}")
            (SRC / name).write_bytes(data)


def rows(name):
    p = SRC / name
    with p.open(newline="") as f:
        yield from csv.DictReader(f)


def load():
    ensure_sources()
    meta = {
        int(m["Stimulus_ID"]): m for m in rows("default.csv") if m["Site"] == "Site0"
    }
    people = {}
    human = defaultdict(list)
    pred = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
    first = {}
    seen = set()
    for row in rows("result.csv"):
        if row["Site"] != "Site0":
            continue
        idx = int(row["Stimulus_ID"])
        g = row["Group"]
        m = meta[idx]
        assert m["label"] == row["label"] and m["Candidates"] == row["Candidates"]
        assert int(m["Proximity"]) + int(row["Proximity"]) == 4
        opts = m["Candidates"].split("+")
        correct = opts.index(m["label"])
        try:
            choice = opts.index(row["Choice"])
        except ValueError:
            assert g != "Humans"
            continue
        assert (correct == choice) == (row["Accuracy"] == "True")
        if g == "Humans":
            who = people.setdefault(row["Participant_ID"], len(people))
            assert (idx, who) not in seen and row["Choice" + row["Response"]] == row[
                "Choice"
            ]
            seen.add((idx, who))
            human[idx].append((who, choice, float(row["Response_Time"])))
            if int(row["Run_ID"].rsplit("_", 1)[-1]) == 12:
                first[who] = idx
        else:
            pred[g][idx][choice] += 1
    ids = np.array(sorted(human))
    n = len(ids)
    assert len(first) == 59
    assert n == 900 and len(people) == 59 and sum(map(len, human.values())) == 2655
    ms = [meta[i] for i in ids]
    objects = [m["Candidates"].split("+") for m in ms]
    labels = np.array([v.index(m["label"]) for v, m in zip(objects, ms)])
    positions = np.array(
        [
            [[float(m[f"option{i}_{j}"]) for j in ("x", "y")] for i in range(1, 5)]
            for m in ms
        ]
    )
    objmask = np.array([[j < len(o) for j in range(4)] for o in objects])
    faces = np.array(
        [
            [float(m["face_" + k]) for k in ("x_min", "y_min", "x_max", "y_max")]
            for m in ms
        ]
    )
    count = np.array([len(human[i]) for i in ids])
    who = np.full((n, 4), -1, int)
    click = who.copy()
    time = np.full((n, 4), np.nan)
    for j, i in enumerate(ids):
        for k, (subject, label, seconds) in enumerate(sorted(human[i])):
            who[j, k] = subject
            click[j, k] = label
            time[j, k] = seconds / 1000
    assert np.all((count >= 2) & (count <= 4))
    lists = np.array([int(m["list_id"]) for m in ms])
    setups = np.array([m["Candidates"] for m in ms])
    for k in set(lists):
        p = who[lists == k]
        assert len(p) == 45 and np.all(p == p[0])
    for k in people.values():
        assert ((who == k).any(1)).sum() == 45
    models = {}
    for model, distr in pred.items():
        x = np.stack([distr[t] for t in ids])
        den = x.sum(1)
        val = den > 0
        x[~val] = objmask[~val]
        x /= x.sum(1, keepdims=True)
        models[model] = x
    return {
        "meta": ms,
        "ids": ids,
        "objects": objects,
        "mask": objmask,
        "labels": labels,
        "who": who,
        "time": time,
        "click": click,
        "count": count,
        "lists": lists,
        "setups": setups,
        "models": models,
        "faces": faces,
        "xy": positions,
        "first": first,
    }
