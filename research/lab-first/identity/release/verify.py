"""Verify additional visual features and reproduce the four model panels."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from rebuild import (
    VOTE,
    digest,
    fileid,
    prepare_weights,
    render,
    restore,
    verify_features,
)


def verify_metadata(folder, data):
    import pyarrow.parquet as pq

    count = 0
    for shard in sorted(folder.glob("train-*.parquet")):
        rows = pq.read_table(
            shard, columns=["photo_id", "model1", "model2", VOTE]
        ).to_pylist()
        for row in rows:
            votes = [v["votedFor"] for v in json.loads(row[VOTE])]
            assert [votes.count("A"), votes.count("B")] == list(data["counts"][count])
            assert row["photo_id"] == data["photos"][count]
            assert [row["model1"], row["model2"]] == list(data["models"][count])
            count += 1
    assert count == 44249


def main(cache, shards):
    allrows = dict(np.load(ROOT / "inputs.npz"))
    base = dict(np.load(ROOT.parent / "inputs.npz"))
    data = {
        "photos": allrows["photos"][allrows["photo"]],
        "models": allrows["editors"][allrows["model"]],
        "counts": allrows["votes"],
        "ids": np.arange(len(allrows["votes"])),
    }
    digests = dict(zip(base["jpeg_codes"], base["jpeg_sha"]))
    digests.update(zip(allrows["codes"], allrows["sha"]))
    cache.mkdir(exist_ok=True, parents=True)
    os.chdir(cache)
    pilot = np.isin(data["photos"], base["photos"])
    if shards:
        verify_metadata(shards, data)
        restore({k: v[pilot] for k, v in data.items()}, shards, digests)
    for key, sha in digests.items():
        assert digest((Path("photos") / (key + ".jpg")).read_bytes()) == sha, key
    data["models"] = np.sort(data["models"], axis=1)
    render(data, ROOT, "release")
    frozen = dict(zip(allrows["codes"], allrows["x"]))
    refs = {}
    for p, models in zip(data["photos"][pilot], data["models"][pilot]):
        for m in models:
            code = fileid(p, m)
            if code in frozen:
                refs[code] = fileid(p, "reference")
    assert len(refs) == len(frozen) == 599
    prepare_weights()
    verify_features(refs, frozen, base["names"])
    print("599 additional features verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--shards", type=Path)
    args = p.parse_args()
    main(args.cache, args.shards.resolve() if args.shards else None)
