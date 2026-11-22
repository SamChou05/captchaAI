"""Verify K400 splits and construct a boundary-independent video sampling grid."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlretrieve

import av
import numpy as np
from torchvision.models.video import MViT_V2_S_Weights, R3D_18_Weights

BASE = "https://s3.amazonaws.com/kinetics/400/annotations"
SPLITS = {
    "train": "a5f585f790f35c080aa13964f14de63171e909575feb843efc1c29bb5cfc6236",
    "val": "358eaf47e7f80ebf9b17d49eb0635ad5e0fdab98a9cbd75ffdd2ee5d5e5b6944",
    "test": "0a552ca4de2bcc5f6da23f370541f59c43fb0f30812d1466323fbd762b93b90e",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def official(ids):
    by_id = {}
    for split, sha in SPLITS.items():
        path = Path(f"k400_{split}.csv")
        if not path.exists():
            urlretrieve(f"{BASE}/{split}.csv", path)
        assert digest(path) == sha
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                uid = row["youtube_id"]
                if uid in ids:
                    assert split == "val" and uid not in by_id
                    by_id[uid] = row
    assert set(by_id) == set(ids)
    return by_id


def sampling(t, duration):
    # Span exactly 1 s between the first and last of 16 samples at 15 Hz.
    left = max(0, duration / 2 - 2)
    right = min(t[-1], duration / 2 + 2)
    lo = max(left, 0.5)
    hi = min(right, t[-1] - 0.5)
    assert lo <= hi
    centers = np.linspace(lo, hi, 9)
    narrow = centers[:, None] + np.linspace(-0.5, 0.5, 16)
    wide = np.linspace(left, right, 16)
    requested = np.vstack([narrow, wide])
    # Choose nearest decoded frame, earlier on ties within 1 nanosecond.
    indices = np.round(abs(requested[:, :, None] - t[None, None, :]), 9).argmin(axis=-1)
    return centers, requested, indices


def main(root):
    available = json.loads((root / "available.json").read_text())
    verified = official(available)
    # Access only category, file and time metadata from the clip manifest.
    fields = ["category", "filename", "duration", "fps", "num_frames"]
    with (root / "clips.jsonl").open() as f:
        metadata = {
            row["id"]: {key: row[key] for key in fields}
            for row in map(json.loads, f)
            if row["id"] in available
        }
    cats = R3D_18_Weights.KINETICS400_V1.meta["categories"]
    assert cats == MViT_V2_S_Weights.KINETICS400_V1.meta["categories"]
    assert len(available) == len(metadata) == 261 and len(cats) == 400
    results = []
    for uid in available:
        source = verified[uid]
        begin, end = int(source["time_start"]), int(source["time_end"])
        label = source["label"]
        expected = f"{uid}_{begin:06d}_{end:06d}.mp4"
        info = metadata[uid]
        assert info["filename"] == expected and available[uid] == "val/" + expected
        assert info["category"].replace("_", " ") == label
        path = root / "videos" / f"{uid}.mp4"
        with av.open(str(path)) as stream:
            stream.streams.video[0].codec_context.thread_count = 1
            t = np.array([frame.time for frame in stream.decode(video=0)])
        assert len(t) == info["num_frames"]
        offset = t[0]
        t -= offset
        assert np.all(np.diff(t) > 0)
        centers, requested, indices = sampling(t, info["duration"])
        results.append(
            {
                "ids": uid,
                "targets": cats.index(label),
                "source_start": begin,
                "source_end": end,
                "sha256": digest(path),
                "duration": info["duration"],
                "fps": info["fps"],
                "annotated_frames": info["num_frames"],
                "decoded_frames": len(t),
                "pts_origin": offset,
                "pts_last": t[-1],
                "times": centers,
                "sample_times": requested,
                "indices": indices,
                "actual": t[indices],
            }
        )
    arrays = {key: np.asarray([r[key] for r in results]) for key in results[0]}
    assert len(np.unique(arrays["targets"])) == 49
    np.savez_compressed("grid.npz", categories=np.array(cats), **arrays)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
