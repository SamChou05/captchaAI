"""Read the two local corpora, retaining only common command labels and pair metadata."""

import json
from pathlib import Path

import numpy as np
from ranking.commands import read, rows

TEACHER = Path(__file__).resolve().parents[1] / "teacher" / "teachers.jsonl"
TOKENS = [
    "left",
    "right",
    "camera_l",
    "camera_r",
    "forward",
    "backward",
    "camera_up",
    "camera_down",
]
MAP = {
    "turn_left": "camera_l",
    "turn_right": "camera_r",
    "tilt_up": "camera_up",
    "tilt_down": "camera_down",
}
OVERLAP = {"sana-wm", "yume-1.5", "Sana WM", "Yume 1.5"}


def wr(source, cache):
    attrs = np.concatenate([cache["x"], cache["align"]], axis=-1).reshape(-1, 23, 54)
    assert len(attrs) == 1520
    codebook = np.array(
        [TOKENS.index(t) if t in TOKENS else -1 for t in cache["tokens"]]
    )
    cmds = codebook[cache["actions"].reshape(-1, 23)]
    ready = (cmds[:, 0] >= 0) & np.all(cmds[:, :4] == cmds[:, :1], axis=1)
    assert np.array_equal(ready[::2], ready[1::2])
    keep = ready[::2]
    ids = cache["ids"][keep]
    pos = np.arange(len(attrs)).reshape(-1, 2)[keep]
    y = {
        r["pair_id"]: {"left": 1, "right": -1, "tie": 0}[r["action"]]
        for r in rows(source / "labels.jsonl")
    }
    teacher = {r["pair_id"]: r["winner"] for r in rows(TEACHER)}
    return {
        "name": "wr",
        "attrs": attrs,
        "commands": cmds,
        "groups": np.repeat(cache["groups"], 2),
        "models": cache["models"].ravel(),
        "index": pos,
        "y": np.array([y[p] for p in ids]),
        "counts": np.ones(len(ids), int),
        "vlm": np.array([teacher.get(p, np.nan) for p in ids]),
    }


def ra(ranking, features):
    clips = json.loads((ranking / "clips.json").read_text())
    pairs = json.loads((ranking / "pairs.json").read_text())
    index = {r["id"]: i for i, r in enumerate(clips)}
    assert np.array_equal(features["ids"], [r["id"] for r in clips])
    cmds = np.array([TOKENS.index(MAP.get(r["action"], r["action"])) for r in clips])
    votes = [r["votes"] for r in pairs]
    assert set("".join(votes)) == {"A", "B"}
    counts = np.array([len(v) for v in votes])
    labels = np.array([(v.count("A") - v.count("B")) / len(v) for v in votes])
    assert counts.sum() == 11450
    assert len({tuple(sorted((r["id1"], r["id2"]))) for r in pairs}) == 1812
    attrs = features["features"]
    return {
        "name": "ra",
        "attrs": attrs,
        "commands": np.repeat(cmds[:, None], attrs.shape[1], axis=1),
        "groups": np.array([r["scene"] for r in clips]),
        "models": np.array([r["model"] for r in clips]),
        "index": np.array([[index[r["id1"]], index[r["id2"]]] for r in pairs]),
        "y": labels,
        "counts": counts,
    }


def load(source, flow, ranking, rapid_features):
    cache = read(source, flow)
    names = cache["names"]
    with np.load(rapid_features) as features:
        assert np.array_equal(names, features["names"])
        datasets = {"wr": wr(source, cache), "ra": ra(ranking, features)}
    for data in datasets.values():
        groups = np.unique(data["groups"])
        np.random.default_rng(9132).shuffle(groups)
        fold = {k: i % 5 for i, k in enumerate(groups)}
        data["fold"] = np.array([fold[g] for g in data["groups"]])
        data["names"] = list(names)
        a, b = data["index"].T
        assert np.array_equal(data["groups"][a], data["groups"][b])
        assert np.array_equal(data["commands"][a], data["commands"][b])
        data["pair_groups"] = data["groups"][a]
        data["pair_folds"] = data["fold"][a]
        known = np.isin(data["models"], list(OVERLAP))
        data["unseen"] = ~(known[a] | known[b])
    return datasets
