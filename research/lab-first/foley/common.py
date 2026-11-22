"""Common identities and complete waveform reading for the Foley study."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
FIELDS = {"fit": "textual_alignment", "quality": "production_quality"}


def read(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def prompts():
    return (ROOT / "ids.txt").read_text().split()


def families():
    d = {k: k for k in prompts()}
    for k in ["P1815", "P1965", "P2065"]:
        d[k] = "P0119"
    for k in ["P1801", "P1951", "P2051"]:
        d[k] = "P0008"
    return d


def build():
    texts = {}
    selected = families()
    with (CACHE / "tables/prompts.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["prompt_id"] in selected:
                texts[r["prompt_id"]] = r["prompt_text"]
    records = {}
    with (CACHE / "tables/ratings.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["prompt_id"]
            if key not in selected:
                continue
            name = r["wav_name"]
            obj = records.setdefault(
                name,
                {
                    "name": name,
                    "prompt": key,
                    "text": texts[key],
                    "family": selected[key],
                    "system": r["system_id"],
                    "expert": {},
                    "non_expert": {},
                },
            )
            vals = {k: int(r[field]) for k, field in FIELDS.items()}
            assert all(1 <= v <= 10 for v in vals.values())
            rs = obj[r["rater_type"]]
            assert r["rater_id"] not in rs
            rs[r["rater_id"]] = vals
    manifest = read(CACHE / "tables/metadata.jsonl")
    for r in manifest:
        if r["wav_name"] not in records:
            continue
        row = records[r["wav_name"]]
        assert row["text"] == r["prompt_text"]
        for regime in ["expert", "non_expert"]:
            v = row[regime]
            assert len(v) == 3
            for k, field in FIELDS.items():
                assert sorted(x[k] for x in v.values()) == sorted(
                    r[regime + "_" + field + "_raw_scores"]
                )
    return [records[k] for k in sorted(records)]


def records():
    import gzip

    return json.loads(gzip.decompress((ROOT / "ratings.json.gz").read_bytes()))


def inputs():
    return [(r["name"], r["text"]) for r in records()]


def audio(name):
    sr, x = wavfile.read(CACHE / "audio" / name)
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / (2 ** (x.dtype.itemsize * 8 - 1))
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x.astype(np.float32)
    assert x.ndim == 1 and np.isfinite(x).all()
    return sr, x


def resample(sr, x, rate):
    divisor = np.gcd(sr, rate)
    return resample_poly(x, rate // divisor, sr // divisor)


if __name__ == "__main__":
    import gzip

    rows = build()
    assert len(rows) == 460
    (ROOT / "ratings.json.gz").write_bytes(
        gzip.compress(json.dumps(rows).encode(), mtime=0)
    )
