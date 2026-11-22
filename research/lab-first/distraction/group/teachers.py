"""Read human-prompted model suggestions at their original coordinates."""

import json
import re
from pathlib import Path

import numpy as np


def rows(filename):
    return json.loads(Path(filename).read_text())


def read_codex(kind):
    ids = rows(kind + ".json")
    votes = np.loadtxt(kind + "/answers.csv", delimiter=",", dtype=int)
    assert votes.shape == (len(ids), 4)
    assert np.array_equal(votes[:, 0], np.arange(1, len(ids) + 1))
    assert np.all((votes[:, 1:3] >= 0) & (votes[:, 1:3] <= 100))
    assert np.all((votes[:, 3] >= 0) & (votes[:, 3] <= 2))
    return {
        item["id"]: (vote[1:3] / 100, int(vote[3])) for item, vote in zip(ids, votes)
    }


def extract(text):
    a = np.array([int(v) for v in re.findall(r"-?\d+", text)])
    if len(a) == 3:
        pt = a[:2]
        confidence = a[-1] if a[-1] in [0, 1, 2] else 1
    elif len(a) in [4, 5]:
        # Qwen frequently provides a box rather than point and omits confidence.
        pt = (a[:2] + a[2:4]) / 2
        confidence = a[-1] if len(a) == 5 and a[-1] in [0, 1, 2] else 1
    else:
        return np.array([np.nan, np.nan]), 0
    return np.clip(pt / 1000, 0, 1), confidence


def read_qwen(file="model.jsonl"):
    q = {}
    for r in map(json.loads, Path(file).read_text().splitlines()):
        key = r["id"]
        assert key not in q
        q[key] = extract(r["text"])
    return q


def read(kind):
    return {"codex": read_codex(kind), "qwen": read_qwen("model_boxes.jsonl")}
