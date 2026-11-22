"""Use the same worker split and automatic teacher as the count curation study."""

import json
import re
import sys
from pathlib import Path

import numpy as np

COUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COUNT))
from keys.active import rescale
from transfer.replay import automatic, distribution, workers


def exact(raw):
    v = str(raw).strip()
    if re.fullmatch(r"[0-9]+(?:\.0+)?\+?", v):
        number = int(float(v.rstrip("+")))
        if v.endswith("+") and number < 9:
            return -1
        return min(9, number)
    return -1


def source():
    with np.load(COUNT / "transfer/cases.npz") as b:
        d = dict(b)
    train = np.flatnonzero(d["split"] == "train")
    test = np.flatnonzero(d["split"] == "test")
    d["allowed"] = workers(d, train, test, True)
    tr_ids = d["annot_ids"][train][d["allowed"][train]]
    te_ids = d["annot_ids"][test][d["allowed"][test]]
    assert not np.intersect1d(tr_ids, te_ids).size
    assert set(d["noun"][train]).isdisjoint(d["noun"][test])
    d["pool"] = train[d["allowed"][train].any(1)]
    d["test"] = test
    models, _, _ = automatic(d)
    raw = models["Qwen + Molmo + Codex"]
    lookup = {
        r["id"]: r["p_present"]
        for r in map(
            json.loads, (COUNT / "keys/presence_binary.jsonl").read_text().splitlines()
        )
    }
    presence = np.array([lookup[k] for k in d["id"]])
    adjusted = rescale(raw, presence)
    d["teacher"] = 0.5 * (adjusted + raw)
    d["counts"] = np.array([[exact(s) for s in row] for row in d["raw_answers"]])
    assert np.allclose(d["teacher"].sum(1), 1)
    return d


def draw(d, seed):
    rng = np.random.default_rng(seed)
    ix = rng.choice(d["pool"], 512, replace=False)
    who = (rng.random((len(ix), 5)) * d["allowed"][ix]).argmax(axis=1)
    assert d["allowed"][ix, who].all()
    values = d["counts"][ix, who]
    human = (values[:, None] == np.arange(10)).astype(float)
    teacher = d["teacher"][ix]
    arms = {
        "human": human,
        "teacher": teacher,
        "codex": np.eye(10)[d["codex"][ix].clip(max=9)],
        "intended": np.eye(10)[d["target"][ix]],
        "teacher_hard": np.eye(10)[teacher.argmax(1)],
        "human_ranges": distribution(d["answers"][ix, who].clip(max=9)),
    }
    entropy = -(teacher * np.log(teacher + 1e-8)).sum(axis=1)
    for key, pick in [
        ("uncertain64", np.argsort(-entropy)[:64]),
        ("random64", rng.choice(512, 64, False)),
    ]:
        mix = teacher.copy()
        used = pick[values[pick] >= 0]
        mix[used] = human[used]
        arms[key] = mix
    uncertain = np.argsort(-entropy)[:64]
    for source in ("codex", "teacher_hard"):
        updated = teacher.copy()
        updated[uncertain] = arms[source][uncertain]
        arms["uncertain64_" + source] = updated
    # Shuffle queried responses within the teacher's predicted count, preserving
    # the correction histogram and testing dependence on the specific image.
    shuffle = np.random.default_rng(seed + 18942)
    used = uncertain[values[uncertain] >= 0]
    updated = teacher.copy()
    hard = teacher.argmax(1)
    for c in np.unique(hard[used]):
        pool = used[hard[used] == c]
        updated[pool] = human[shuffle.permutation(pool)]
    arms["uncertain64_shuffle"] = updated
    labels = d["dataset_id"][ix]
    groups = np.unique(labels)
    heldout = rng.permutation(groups)[: round(0.2 * len(groups))]
    valid = np.isin(labels, heldout)
    assert not (set(labels[valid]) & set(labels[~valid]))
    return ix, who, valid, arms
