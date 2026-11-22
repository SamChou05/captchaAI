"""Extract 2.13-second windows from expert-labeled CameraBench GIF previews."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow.extract import WIDTH, slot
from source.prepare import fetch, read_index, replace

CAMERA = "syCen/CameraBench"
REVISION = "659f73c8899d81ffebd85876e3cdd137435b5e1b"
BASE = f"https://huggingface.co/datasets/{CAMERA}/resolve/{REVISION}"
ACAM = "https://huggingface.co/datasets/Yuwen2024/ACaM-Bench/resolve/416a728dba34db8a51079c7ee4465276f8236f21"
TABLES = {
    "test.jsonl": (
        BASE,
        "b47eaa72f7409af8793faced164ec494f1fdce1fe6258e7a246078f9497ed8fa",
    ),
    "real_video_test.jsonl": (
        ACAM,
        "484e128e030a727d50969b278bb884b5ac978531a523f6a8b8be5a19a3f18e13",
    ),
}
MOVEMENTS = {
    "pan-left": ("Pan left", "camera_l"),
    "pan-right": ("Pan right", "camera_r"),
    "truck-left": ("Trucking left", "left"),
    "truck-right": ("Trucking right", "right"),
    "dolly-in": ("Push in", "forward"),
    "dolly-out": ("Pull out", "backward"),
    "tilt-up": ("Tilt up", "camera_up"),
    "tilt-down": ("Tilt down", "camera_down"),
}


def cohort(cache):
    tables = {}
    for name, (base, digest) in TABLES.items():
        fetch(cache, name, digest, base)
        with (cache / name).open() as file:
            tables[name] = list(map(json.loads, file))
    atomic = {
        Path(r["image"]).name: r
        for r in tables["real_video_test.jsonl"]
        if r["source"] == "CameraMotionBench" and r["duration"] >= 32 / 15
    }
    for row in tables["test.jsonl"]:
        verified = atomic.get(Path(row["path"]).name)
        labels = set(row["labels"])
        common = labels & MOVEMENTS.keys()
        if not verified or len(common) != 1:
            continue
        if any(
            label.startswith(("arc-", "roll-", "pedestal-", "zoom-"))
            for label in labels
        ):
            continue
        expected, token = MOVEMENTS[common.pop()]
        if verified["camera movement"] == [expected]:
            path = "videos_gif/" + Path(row["Video"]).name
            yield {"path": path, "label": token, "duration": verified["duration"]}


def window(cache, row):
    with Image.open(cache / row["path"]) as im:
        times = []
        duration = 0
        for i in range(im.n_frames):
            im.seek(i)
            times.append(duration)
            duration += im.info["duration"] / 1000
        times = np.array(times) * row["duration"] / duration
        start = (row["duration"] - 32 / 15) / 2
        samples = [int(np.argmin(abs(times - (start + i / 15)))) for i in range(32)]
        features = []
        for i in range(4):
            frames = {}
            for offset in (0, 3, 7):
                im.seek(samples[i * 8 + offset])
                frame = cv2.resize(
                    np.asarray(im.convert("RGB")),
                    (WIDTH, round(im.height * WIDTH / im.width)),
                    interpolation=cv2.INTER_AREA,
                )
                frames[offset] = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            # Only the discarded alignment statistics depend on this fixed placeholder.
            features.append(slot(frames, "forward")[0])
    return {
        **row,
        "group": Path(row["path"]).name.split(".")[0],
        "samples": samples,
        "gif_seconds": duration,
        "nframes": len(times),
        "features": np.asarray(features).round(6).tolist(),
    }


def main(cache):
    rows = list(cohort(cache))
    if len(rows) != 216:
        raise ValueError("Unexpected number of eligible clips")
    hashes = read_index(cache, CAMERA, REVISION)

    def get(row):
        fetch(cache, row["path"], hashes[row["path"]], BASE)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(get, rows))
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = pool.map(lambda row: window(cache, row), rows)
        data = "".join(json.dumps(r, allow_nan=False) + "\n" for r in results)
    replace(cache / "external.jsonl", data.encode())
    print("Verified and processed 216 human-annotated clips.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
