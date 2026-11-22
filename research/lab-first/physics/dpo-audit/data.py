"""Materialize a compact table of general scores for auditing the PhyWorld funnel."""

import hashlib
import json
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(os.getenv("PHYGROUND", "/private/tmp/lab-first/physics-events"))
REV = "daafe35165db3c3f6832d92039c9ae8d6808274a"
AXES = ("SA", "PTV", "persistence")


def read(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def prepare():
    files = [
        ROOT / "prompts/phyground.json",
        *sorted((ROOT / "annotations").glob("annotator_*.json")),
    ]
    assert len(files) == 353
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\x00")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    prompts = {r["id"]: r for r in read(files[0])}
    assert len(prompts) == len(set(r["prompt"] for r in prompts.values())) == 250
    rows = []
    laws = defaultdict(set)
    match = []
    for f in files[1:]:
        v = read(f)
        assert len(v["annotations"]) == v["num_annotations"]
        u = int(v["annotator_id"].split("_")[-1])
        for r in v["annotations"]:
            p = r["prompt_id"]
            assert r["video"] == prompts[p]["id_stem"]
            law = tuple(sorted(r["physical_laws"]))
            laws[p].add(law)
            match.append(law == tuple(sorted(prompts[p]["physical_laws"])))
            ranks = r["scores"]["general"]
            rows.append((p, r["model"], u, *[ranks.get(a, 0) for a in AXES]))
    assert len(rows) == 4576 and len(set(tuple(i[:3]) for i in rows)) == 4576
    assert len(laws) == 250 and all(len(x) == 1 for x in laws.values())
    models = sorted({r[1] for r in rows})
    ids = {v: i for i, v in enumerate(models)}
    table = np.array([(p, ids[m], u, *s) for p, m, u, *s in rows], dtype="int16")
    np.savez_compressed(
        "general.npz",
        table=table,
        generators=models,
        axes=AXES,
        annotations_digest=digest.hexdigest(),
        law_matches=match,
    )


def build(d, raw=False):
    scores = defaultdict(dict)
    screens = defaultdict(list)
    for i, (prompt, model, user, *x) in enumerate(d["table"].tolist()):
        assert set(x) <= set(range(6))
        clip = (prompt, model)
        if all(x):
            scores[clip][user] = tuple(x)
        if raw or all(x):
            screens[(prompt, user)].append(clip)
    views = defaultdict(list)
    for (p, u), clips in screens.items():
        for a, b in combinations(sorted(clips), 2):
            views[a, b].append(u)
    return scores, screens, views


def assemble(d):
    scores, groups, views = build(d)
    _, rawgroups, rawviews = build(d, True)
    pairs = []
    prompts = sorted(set(key[0] for key in scores))
    for prompt in prompts:
        keys = [(prompt, i) for i in range(len(d["generators"]))]
        for a, b in combinations(keys, 2):
            x = scores[a]
            y = scores[b]
            assert x and y
            mean_num = np.sum(list(x.values()), axis=0) * len(y) - np.sum(
                list(y.values()), axis=0
            ) * len(x)
            assert set(views[a, b]) == set(x) & set(y)
            pairs.append(
                dict(
                    prompt=prompt,
                    i=a[1],
                    j=b[1],
                    nx=len(x),
                    ny=len(y),
                    n=len(views[a, b]),
                    raw=len(rawviews[a, b]),
                    num=mean_num,
                    den=len(x) * len(y),
                )
            )
    return scores, groups, rawgroups, pairs


def load():
    return dict(np.load("general.npz"))


if __name__ == "__main__":
    prepare()
