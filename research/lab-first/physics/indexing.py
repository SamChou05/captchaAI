"""Index physics comparisons by exact candidate clip."""

import gzip
import json
from pathlib import Path

import pyarrow.parquet as pq

MODES = ["blind", "looks_like_reference"]


def read():
    clips = {}
    counts = []
    seen = set()
    for filename in sorted(Path("data").glob("*.parquet")):
        for r in pq.read_table(filename).to_pylist():
            a, b = r["video1"], r["video2"]
            key = tuple(sorted((a, b)))
            assert key not in seen, (r["model1"], r["model2"])
            seen.add(key)
            for j in "12":
                url = r["video" + j]
                item = [r["prompt"], r["model" + j]]
                if url in clips:
                    assert clips[url] == item
                clips[url] = item
            row = [a, b]
            for mode in MODES:
                records = r["detailed_results_" + mode]
                votes = [v["votedFor"] for v in json.loads(records)] if records else []
                assert set(votes) <= set("AB")
                row.extend([votes.count("A"), votes.count("B")])
            counts.append(row)
    paths = sorted(clips)
    scenes = sorted({v[0] for v in clips.values()})
    models = sorted({v[1] for v in clips.values()})
    lookup = {u: i for i, u in enumerate(paths)}
    meta = [[scenes.index(clips[p][0]), models.index(clips[p][1])] for p in paths]
    catalog = dict(paths=paths, scenes=scenes, models=models, meta=meta)
    rows = [[lookup[a], lookup[b], *s] for a, b, *s in counts]
    for name, value in [("catalog", catalog), ("counts", rows)]:
        Path(name + ".json.gz").write_bytes(
            gzip.compress(json.dumps(value).encode(), mtime=0)
        )
    print(
        len(clips),
        len(scenes),
        len(models),
        len(counts),
        sum(sum(c[2:]) for c in counts),
    )


if __name__ == "__main__":
    read()
