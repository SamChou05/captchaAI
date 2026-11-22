"""Verify the mirror's labels against the Google release and audit split and join integrity."""

from pathlib import Path
import csv, io, json
import numpy as np
from tfrecord.reader import tfrecord_loader
from PIL import Image

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
DATA = ROOT / "data"


def main():
    cases = {r["filename"]: r for r in csv.DictReader(open(DATA / "items.csv"))}
    assert len(cases) == len({r["pixels_sha256"] for r in cases.values()}) == 1467
    train = {r["prompt_hash"] for r in cases.values() if r["split"] == "train"}
    test = {r["prompt_hash"] for r in cases.values() if r["split"] == "test"}
    assert not train & test
    seen = set()
    for split in ("test", "train"):
        n = 0
        for ann in tfrecord_loader(str(WORK / (split + ".tfrecord")), None):
            n += 1
            name = ann["filename"].decode()
            if name not in cases:
                continue
            row = cases[name]
            assert split == row["split"] and name not in seen
            seen.add(name)
            a = np.asarray(Image.open(io.BytesIO(ann["artifact_map"])))
            b = np.asarray(Image.open(WORK / "maps" / (row["id"] + ".png")))
            assert np.array_equal(a, b)
            for k in ("artifact_score", "overall_score"):
                assert float(row[k]) == float(ann[k][0])
        assert n == ({"train": 15810, "test": 955}[split]), (n, split)
    assert seen == set(cases)
    print("Verified 1,467 maps and both scores against Google.")
    for prefix, n in [("", 1467), ("fresh_", 256), ("sdg_", 128)]:
        rows = list(csv.DictReader(open(DATA / (prefix + "items.csv"))))
        ids = {r["id"] for r in rows}
        assert len(rows) == len(ids) == n
        q = [r["id"] for r in map(json.loads, open(DATA / (prefix + "qwen.jsonl")))]
        assert set(q) == ids and len(q) == n
        ds = {r["id"] for r in rows if not prefix and r["split"] == "test"}
        expected = ids if prefix else set(sorted(ds)[:128])
        records = list(map(json.loads, open(DATA / (prefix + "imagedoctor.jsonl"))))
        assert len(records) == len(expected) and {r["id"] for r in records} == expected
        print(
            prefix or "richhf",
            len(ids),
            len(records),
            "missing specialist tokens",
            sum(r["point"] is None for r in records),
        )
    pairs = list(csv.DictReader(open(DATA / "pairs.csv")))
    assert len({(r["left"], r["right"]) for r in pairs}) == len(pairs) == 462
    assert sum(int(r["left_votes"]) != int(r["right_votes"]) for r in pairs) == 400
    print(
        "Verified disjoint splits, 462 distinct pairs, 400 decisive preference labels."
    )


if __name__ == "__main__":
    main()
