"""Regenerate the validated Sora cohort and raw ordinal histograms in a scratch copy."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

REVISION = "dc26897e19db6f91ba87afc572680381765a42d3"
ROOT = f"https://huggingface.co/datasets/Rapidata/sora-video-generation-physics-likert-scoring/resolve/{REVISION}/"
PARQUET_SHA = "71317af4a2985ebb8c26c666c3865762d9a8b6663cfa2a957915124e92201c13"


def read(url, expected):
    with urlopen(url, timeout=90) as f:
        blob = f.read()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {url}")
    return blob


def votes(ids):
    blob = read(ROOT + "data/train-00000-of-00001.parquet", PARQUET_SHA)
    rows = pq.read_table(io.BytesIO(blob)).to_pylist()
    out = []
    for r in rows:
        uid = r["FileName"].split("_")[0]
        if uid in ids:
            values = [6 - int(v["selectedCategory"][0]) for v in r["DetailedResults"]]
            out.append({"id": uid, "counts": [values.count(k) for k in range(1, 6)]})
    assert {r["id"] for r in out} == ids
    Path("counts.jsonl").write_text("".join(json.dumps(v) + "\n" for v in out))


def video(r):
    dest = Path(r["path"])
    assert dest.parent == Path("videos")
    assert r["url"].startswith(ROOT)
    target = r["sha256"]
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == target:
        return
    p = dest.with_suffix(".part")
    p.write_bytes(read(r["url"], target))
    p.replace(dest)


def main():
    rows = list(map(json.loads, Path("manifest.jsonl").read_text().splitlines()))
    rows = [r for r in rows if r["id"] not in ("147", "150")]
    ids = {r["id"] for r in rows}
    assert len(ids) == len(rows) == 180
    votes(ids)
    Path("videos").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(video, rows))


if __name__ == "__main__":
    main()
