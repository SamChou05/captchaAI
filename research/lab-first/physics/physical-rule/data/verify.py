"""Verify panel selection without verdicts and independently check ranking arithmetic."""

import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import select_cohort


def verify():
    original = select_cohort.read

    def permute(split):
        rs = original(split)
        for row in rs:
            names = list(select_cohort.STATUS)
            values = [row[k] for k in names]
            for k, v in zip(names, values[1:] + values[:1]):
                row[k] = v
            row["pc"] = row["sa"] = row["joint"] = None
        return rs

    blind = list(map(json.loads, open("blind_manifest.jsonl")))
    select_cohort.read = permute
    try:
        assert select_cohort.freeze() == blind
    finally:
        select_cohort.read = original
    provenance = {
        r["video_url"]: r for split in ("train", "test") for r in original(split)
    }
    full = list(map(json.loads, open("manifest.jsonl")))
    sizes = json.load(open("hashes.json"))
    assert len({v["sha256"] for v in sizes.values()}) == 320
    for r, pub in zip(full, blind, strict=True):
        assert {k: r[k] for k in pub} == pub
        assert not set(pub) & {"pc", "sa", "rule_label"}
        src = provenance[r["url"]]
        assert r["caption"] == src["caption"]
        statuses = [
            code
            for col, code in select_cohort.STATUS.items()
            if r["rule"] in select_cohort.parse(src[col])
        ]
        assert statuses == [r["rule_label"]]
        assert r["rule"] in select_cohort.parse(src["metadata_rules"])
        assert 3 <= len(r["rule"].split()) <= 10 and all(
            float(src[x]) == r[x] for x in ["sa", "pc"]
        )
        if Path("videos").is_dir():
            data = Path(r["path"]).read_bytes()
            assert (
                len(data) == sizes[r["id"]]["bytes"]
                and hashlib.sha256(data).hexdigest() == sizes[r["id"]]["sha256"]
            )
    train = [r for r in full if r["split"] == "train"]
    test = [r for r in full if r["split"] == "test"]
    assert (len(train), len(test)) == (128, 192)
    for k in ("rule", "caption", "url", "id"):
        assert not {x[k] for x in train} & {x[k] for x in test}
    pairs = defaultdict(list)
    for r in test:
        pairs[r["pair"]].append(r)
    assert len(pairs) == 96
    for a, b in pairs.values():
        assert (
            a["rule"] == b["rule"]
            and a["caption"] == b["caption"]
            and a["generator"] != b["generator"]
        )
    seen = set()
    ids = {r["id"]: r for r in full}
    mapping = json.load(open("reader_map.json"))
    panel_sha = json.load(open("packet_sha256.json"))
    for name, v in mapping.items():
        assert len(v) == 160 and not seen & set(v.values())
        assert Counter(ids[i]["pair"] for i in v.values() if ids[i]["pair"]) == Counter(
            {k: 1 for k in pairs}
        )
        seen.update(v.values())
        responses = list(csv.reader(open(name + ".csv")))
        assert list(v) == [r[0] for r in responses]
        assert all(
            code in ["Y", "N", "?"] and rating in ["1", "2", "3", "4", "5"]
            for uid, code, rating in responses
        )
        dirname = Path("packets") / name
        if dirname.exists():
            for f, sha in panel_sha[name].items():
                assert hashlib.sha256((dirname / f).read_bytes()).hexdigest() == sha
    assert seen == set(ids)
    print(
        "Verified blind sample, source labels, people-independent packet allocation and reads"
    )
    return full


def rank():
    a = np.load("corpus/predictions.npz")
    keys = ["raw", "text", "text_one_either", "text_one_both", "text_all_both"]
    result = {k: [] for k in keys}
    by = defaultdict(list)
    for i, g in enumerate(a["group"]):
        by[g].append(i)
    arrays = dict(a)
    target = json.load(open("corpus/ranking.json"))["strict"]["all"]
    pc = arrays["pc"]
    for ps in by.values():
        for x, y in itertools.combinations(ps, 2):
            if pc[x] == pc[y]:
                continue
            if pc[x] < pc[y]:
                x, y = y, x
            assert arrays["fold"][x] == arrays["fold"][y]

            def win(k, l):
                return np.mean(
                    [
                        float(i > j) + 0.5 * (i == j)
                        for i in arrays[k][x]
                        for j in arrays[l][y]
                    ]
                )

            for method in ["raw", "text"]:
                result[method].append(win(method, method))
            result["text_one_either"].append(
                (win("text", "text_one") + win("text_one", "text")) / 2
            )
            result["text_one_both"].append(win("text_one", "text_one"))
            result["text_all_both"].append(win("text_all", "text_all"))
    for key, values in result.items():
        assert len(values) == target["pairs"]
        assert abs(np.mean(values) - target["methods"][key]["accuracy"]) < 1e-12
    print("Verified independent all-pairs enumeration")


if __name__ == "__main__":
    verify()
    rank()
