"""Fetch only the MathWriting glyph bank and the two independent ink studies."""

import csv
import gzip
import hashlib
import json
import random
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

WORK = Path(".work")
GOOGLE = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"
HWRT = "https://zenodo.org/api/records/50022/files/2015-01-28-data.tar/content"
UJI = "https://archive.ics.uci.edu/static/public/177/uji+pen+characters+version+2.zip"
ALPHABETS = {
    "uji": list("012356789-<>()"),
    "math": [
        chr(92) + s
        for s in "alpha beta gamma delta eta mu nu omega rho sigma Delta Omega partial int infty propto subset supset".split()
    ]
    + ["<", ">"],
}
ACTIVE = set().union(*ALPHABETS.values())


def fetch(name, url, limit, part=False):
    path = WORK / name
    if not path.exists():
        headers = {"Range": f"bytes=0-{limit - 1}"} if part else {}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=240) as res:
            body = res.read(limit if part else limit + 1)
        assert len(body) <= limit
        path.write_bytes(body)
    return path


def digest(path, algo="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algo).hexdigest()


def user_split(user):
    return int(hashlib.sha256(user.encode()).hexdigest(), 16)


def normalize(coords):
    coords = np.asarray(coords, dtype=float)
    lo = coords.min(0)
    hi = coords.max(0)
    return (2 * coords - hi - lo) / max((hi - lo).max(), 1e-8)


def sample(coords):
    coords = normalize(coords)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    t = np.linspace(0, length[-1], 48)
    return np.stack([np.interp(t, length, c) for c in coords.T], axis=1)


def record(label, writer, strokes, source, session=1):
    pts = np.concatenate(strokes)
    duration = float(pts[:, 2].max() - pts[:, 2].min()) if pts.shape[1] == 3 else None
    one = len(strokes) == 1
    return dict(
        label=label,
        writer=writer,
        source=source,
        session=session,
        duration_ms=duration,
        strokes=len(strokes),
        points=sample(pts[:, :2]).tolist() if one else None,
    )


def google():
    path = fetch("google.gz", GOOGLE, 90 * 2**20, True)
    assert digest(path) == "a721caeb470e34799936fe65ebe64999ccf037dcd4327e025a67dff73caa61c9"
    rows = []
    count = 0
    with gzip.open(path) as raw, tarfile.open(fileobj=raw, mode="r|") as z:
        for entry in z:
            if "/symbols/" not in entry.name:
                if count:
                    break
                continue
            if not entry.name.endswith("inkml"):
                continue
            count += 1
            root = ET.fromstring(z.extractfile(entry).read())
            label = root.find("{*}annotation[@type='label']").text
            if label in ACTIVE:
                strokes = [
                    np.array([[float(j) for j in p.split()] for p in t.text.split(",")])
                    for t in root.findall("{*}trace")
                ]
                rows.append(record(label, "google", strokes, "google"))
    assert count == 6423
    return rows


def hwrt():
    path = fetch("data.tar", HWRT, 141000000)
    assert digest(path, "md5") == "2bf1d089ce65c0a39e57064516f1bd1c"
    # The huge anonymized pool has one shared ID. Bound training work by
    # reservoir sampling; keep it completely separate from account evaluation.
    labels = {}
    reservoir = defaultdict(list)
    counts = Counter()
    rng = random.Random(418)
    earliest = {}
    with tarfile.open(path, "r|bz2") as z:
        for item in z:
            f = z.extractfile(item)
            if item.name == "symbols.csv":
                for r in csv.DictReader((line.decode() for line in f), delimiter=";"):
                    labels[r["symbol_id"]] = r["latex"]
                continue
            assert item.name in ("test-data.csv", "train-data.csv")
            f.readline()
            for line in f:
                sid, writer, trace, _ = line.split(b";", 3)
                label = labels.get(sid.decode())
                if label not in ACTIVE:
                    continue
                strokes = json.loads(trace)
                if not strokes or not all(strokes):
                    continue
                idx = counts[label]
                pooled = writer == b"16925"
                if pooled:
                    if len(strokes) != 1:
                        continue
                    counts[label] += 1
                    slot = idx if idx < 64 else rng.randrange(idx + 1)
                    if slot >= 64:
                        continue
                else:
                    when = strokes[0][0]["time"]
                    if when is None or when < 10**12:
                        continue
                    key = (label, writer)
                    if key in earliest and when >= earliest[key][0]:
                        continue
                points = [np.array([[p["x"], p["y"], p.get("time") or 0] for p in s]) for s in strokes]
                row = record(label, writer.decode(), points, "pooled" if pooled else "math")
                if pooled:
                    if slot == len(reservoir[label]):
                        reservoir[label].append(row)
                    else:
                        reservoir[label][slot] = row
                else:
                    earliest[key] = (when, row)
    return [row for pool in reservoir.values() for row in pool] + [row for _, row in earliest.values()]


def uji():
    path = fetch("uji.zip", UJI, 5000000)
    assert digest(path) == "0881b522911b99d9922820289441b50fd3d307f71cd7f9cc70e86872424a5f90"
    rows = []
    with zipfile.ZipFile(path) as z:
        lines = iter(z.read("ujipenchars2.txt").decode("latin1").splitlines())
    for line in lines:
        if not line.startswith("WORD "):
            continue
        _, label, user = line.split()
        size = int(next(lines).split()[-1])
        strokes = [
            np.array(next(lines).split("#")[1].split(), dtype=float).reshape(-1, 2) for _ in range(size)
        ]
        if label in ALPHABETS["uji"]:
            writer, session = user.split("-")
            rows.append(record(label, writer, strokes, "uji", int(session)))
    assert len(rows) == 60 * 2 * len(ALPHABETS["uji"])
    return rows


def partition(rows, name):
    data = [r for r in rows if r["label"] in ALPHABETS[name] and r["source"] in (name, "pooled", "google")]
    writers = {r["writer"] for r in data if r["source"] == name}
    if name == "uji":
        train = sorted([w for w in writers if w.startswith("trn")], key=user_split)
        assert len(train) == 40 and len(writers) == 60
        history = set(train[:20])
    else:
        history = {w for w in writers if user_split(w) % 5 == 0}
    for r in data:
        if r["source"] in ("google", "pooled"):
            role = r["source"]
        elif r["writer"] in history:
            role = "history"
        elif name == "uji":
            role = "donor" if r["writer"].startswith("trn") else "test"
        else:
            role = "fold" + str(user_split(r["writer"]) % 5)
        r["role"] = "second" if role == "donor" and r["session"] == 2 else role
    return [r for r in data if r["session"] == 1 or r["role"] in ("test", "second")]


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    for method in [google, uji, hwrt]:
        out = method()
        (WORK / (method.__name__ + ".json")).write_text(json.dumps(out, allow_nan=False))
        print(method.__name__, len(out), flush=True)
