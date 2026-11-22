"""Reduce the vendor manifest to the numeric evidence required for reanalysis."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from common import ROOT, groups


def materialize():
    examples = groups(with_labels=True)
    ids = sorted(examples)
    split = json.loads(Path("split.json").read_text())
    assert set(split) == set(ids)
    items = [v for i in ids for v in examples[i]]
    lengths = np.array([len(examples[i]) for i in ids])
    starts = np.r_[0, lengths.cumsum()[:-1]]
    data = dict(
        image_id=ids,
        group=[split[i]["group"] for i in ids],
        fold=[split[i]["fold"] for i in ids],
        owner=np.repeat(np.arange(len(ids)), lengths),
        starts=starts,
        sample=[r["sample_id"] for r in items],
        rect=[r["rect"] for r in items],
        flag=[r["flag"] for r in items],
        y=[r["y"] for r in items],
        s=[r["score"] / r["threshold"] if r["covered"] else 0 for r in items],
        covered=[r["covered"] for r in items],
    )
    np.savez_compressed("evidence.npz", **data)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "manifest.jsonl", ROOT / "scores.jsonl", Path("split.json"))
    }
    Path("inputs.sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")


def reader(sample, path):
    mapping = json.loads(Path("mapping.json").read_text())
    assert set(sample) == set(mapping.values()) and len(sample) == len(mapping) == 281
    values = {}
    with open(path) as f:
        for i, (uid, answer, percent) in enumerate(csv.reader(f), 1):
            p = int(percent)
            assert uid == f"G{i:03d}" and 0 <= p <= 100
            assert answer == ("?" if p == 50 else "N" if p > 50 else "Y"), uid
            values[mapping[uid]] = p / 100
    return np.array([values[k] for k in sample])


def load(with_reader=False):
    d = dict(np.load("evidence.npz"))
    starts = d["starts"]
    n = np.diff(np.r_[starts, len(d["s"])])
    first = d["y"][starts].astype(bool)
    count = np.add.reduceat(d["y"], starts)
    other = count - first > 0
    state = np.where(first, 1, 2 * other)
    flags = np.add.reduceat(d["flag"], starts)
    d.update(n=n, top=first, other=other, defect=count > 0, state=state, flags=flags)
    if with_reader:
        d["blind"] = reader(d["sample"][starts], Path("answers.csv"))
    return d


def primary(d):
    with open("results/predictions.csv") as f:
        rows = list(csv.DictReader(f))

    assert all(r["image_id"] == key for r, key in zip(rows, d["image_id"], strict=True))

    def original(name):
        return np.array(
            [
                [float(q[f"{name}_{t}"]) for t in ("clean", "top", "other_only")]
                for q in rows
            ]
        )

    return {n: original(n) for n in ("scores", "independent", "informed", "ensemble")}


def features(d, blind=False):
    starts = d["starts"]
    s = np.log1p(np.maximum(0, d["s"]))
    x, y, X, Y = d["rect"].T
    w = np.rint(X) - x.astype(int)
    h = np.rint(Y) - y.astype(int)
    assert min(w.min(), h.min()) > 0
    area = np.log(w * h)
    aspect = np.abs(np.log(w / h))
    owner = d["owner"]
    top = np.zeros(len(s))
    top[starts] = 1
    log_n = np.log(d["n"])
    crop = np.column_stack([s, s**2, area, aspect, log_n[owner], top, d["covered"]])
    rows = []
    for i, (start, count) in enumerate(zip(starts, d["n"])):
        block = s[start : start + count]
        assert np.all(block[:-1] >= block[1:])
        a, b, c, d4, e = np.pad(block[:5], (0, max(0, 5 - count)))
        stats = [
            log_n[i],
            a,
            b,
            c,
            e,
            a - b,
            np.median(block),
            np.mean(block),
            np.std(block),
            np.log1p(np.sum(block[1:] ** 2)),
            *[np.log1p(np.sum(block > np.log1p(t))) for t in (0.5, 1, 1.5)],
            area[start],
            aspect[start],
            np.mean(area[start : start + count]),
            np.mean(d["covered"][start : start + count]),
        ]
        rows.append(stats)
    pic = np.array(rows)
    if blind:
        p = d["blind"].reshape(len(pic), -1)
        pic = np.column_stack([pic, p])
        crop = np.column_stack([crop, p[owner] * top[:, None]])
    return pic, crop


if __name__ == "__main__":
    materialize()
