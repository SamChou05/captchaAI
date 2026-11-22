"""Build independent full-trajectory preference packets from a fixed training sample."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

SAMPLE_SEED = 8271
READER_SEEDS = (9130, 9131, 9132)
MOTION = {
    "left": "Sidestep left",
    "right": "Sidestep right",
    "forward": "Move forward",
    "backward": "Move backward",
    "forward_left": "Move diagonally forward-left",
    "forward_right": "Move diagonally forward-right",
    "backward_left": "Move diagonally backward-left",
    "backward_right": "Move diagonally backward-right",
    "camera_l": "Turn left",
    "camera_r": "Turn right",
    "camera_up": "Tilt up",
    "camera_down": "Tilt down",
    "camera_dl": "Turn left + Tilt down",
    "camera_dr": "Turn right + Tilt down",
    "camera_ul": "Turn left + Tilt up",
    "camera_ur": "Turn right + Tilt up",
}
WIDTH, HEIGHT = 192, 108
BAND = 30
GUTTER = 18


def segments(row):
    assert row["frames_per_action"] == 8 and row["num_frames"] == 184
    start = 0
    result = []
    for token, run in groupby(row["actions"]):
        stop = start + 8 * len(list(run))
        command = " + ".join(MOTION[x] for x in token.split("+"))
        result.append((start, stop, command))
        start = stop
    assert start == 184
    return result


def load_strips(path, runs):
    timeline = [[start, (start + stop - 1) // 2, stop - 1] for start, stop, _ in runs]
    keep = {index for triplet in timeline for index in triplet}
    frames = {}
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == 15
        for index in range(184):
            if not capture.grab():
                raise ValueError(f"Missing frame {index} in {path}")
            if index in keep:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index} in {path}")
                frames[index] = cv2.resize(
                    frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
                )
    finally:
        capture.release()
    return [np.hstack([frames[index] for index in triplet]) for triplet in timeline]


def panel(runs, a, b):
    size = (len(runs) * (HEIGHT + BAND), WIDTH * 6 + GUTTER, 3)
    image = np.full(size, 24, dtype=np.uint8)
    for i, (start, stop, command) in enumerate(runs):
        y = i * (HEIGHT + BAND)
        for label, strips, x in [("A", a, 0), ("B", b, WIDTH * 3 + GUTTER)]:
            caption = f"{label}     {start / 15:.2f} - {stop / 15:.2f} s     {command}"
            cv2.putText(
                image,
                caption,
                (x + 7, y + 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            image[y + BAND : y + BAND + HEIGHT, x : x + WIDTH * 3] = strips[i]
    return image


def orders(base):
    with np.load(base) as data:
        train = np.flatnonzero(data["split"] == "train")
        indices = np.random.default_rng(SAMPLE_SEED).choice(train, 64, replace=False)
        sample = data["ids"][indices].tolist()
    assert len(set(sample)) == 64
    keys = {pair_id: [] for pair_id in sample}
    for reader, seed in enumerate(READER_SEEDS, start=1):
        rng = np.random.default_rng(seed)
        permuted = rng.permutation(sample)
        first = rng.permutation(["left"] * 32 + ["right"] * 32)
        for pos, (pair_id, source) in enumerate(zip(permuted, first), start=1):
            keys[pair_id].append({"reader": reader, "pos": pos, "a": str(source)})
    return keys


def build(source, base, out):
    manifest = {
        r["pair_id"]: r
        for r in map(json.loads, (source / "manifest.jsonl").read_text().splitlines())
    }
    keys = orders(base)
    cv2.setNumThreads(1)
    for reader in range(1, len(READER_SEEDS) + 1):
        packet = out / f"reader{reader}"
        packet.mkdir(parents=True)
        shutil.copyfile(
            Path(__file__).with_name("protocol.md"), packet / "instructions.md"
        )

    def write(pair_id):
        row = manifest[pair_id]
        runs = segments(row)
        strips = {
            side: load_strips(source / row[side], runs) for side in ("left", "right")
        }
        for item in keys[pair_id]:
            a = item["a"]
            b = "right" if a == "left" else "left"
            dest = out / f"reader{item['reader']}" / f"pair_{item['pos']:02}.jpg"
            ok = cv2.imwrite(
                str(dest),
                panel(runs, strips[a], strips[b]),
                [cv2.IMWRITE_JPEG_QUALITY, 87],
            )
            if not ok:
                raise OSError(f"Could not write {dest}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write, keys))
    (out / "key.json").write_text(json.dumps(keys, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    build(args.source, args.base, args.out)
