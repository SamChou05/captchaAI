"""Build two independent observer packets, with a separate key for each arm."""

import argparse
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SEEDS = {"blind": 49971, "informed": 49972}
PREFIX = (0, 7, 13, 20, 26, 33)
EXTRA = (41, 49, 57, 64, 72, 80)
SAMPLED = PREFIX + EXTRA


def read(path, indices):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        assert (
            cap.get(cv2.CAP_PROP_FPS) == 16 and cap.get(cv2.CAP_PROP_FRAME_COUNT) == 81
        )
        output = []
        for index in range(81):
            ok = cap.grab()
            if not ok:
                raise ValueError(f"Missing frame {index} in {path}")
            if index in indices:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index} in {path}")
                output.append(
                    cv2.resize(frame, (208, 120), interpolation=cv2.INTER_AREA)
                )
        return output
    finally:
        cap.release()


def caption(text):
    band = np.full((29, 208 * 6, 3), 24, np.uint8)
    cv2.putText(
        band,
        text,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return band


def panel(arm, a, b, instruction):
    rows = []
    if arm == "informed":
        rows.append(caption("Requested: camera " + instruction))
    for name, frames in [("A", a), ("B", b)]:
        rows.extend((caption(name + "     0.00 - 2.06 s"), np.hstack(frames[:6])))
        if arm == "informed":
            rows.extend((caption(name + "     2.56 - 5.00 s"), np.hstack(frames[6:])))
    return np.vstack(rows)


def build(data, out):
    pairs = json.loads((data / "bank64.json").read_text())
    keys = {r["pair_id"]: {} for r in pairs}
    for arm, seed in SEEDS.items():
        rng = random.Random(seed)
        ids = list(keys)
        rng.shuffle(ids)
        sides = ["A", "B"] * 32
        rng.shuffle(sides)
        for i, (pid, first) in enumerate(zip(ids, sides), 1):
            keys[pid][arm] = {"pos": i, "first": first}
        folder = out / arm
        folder.mkdir(parents=True)
        shutil.copyfile(
            Path(__file__).with_name(arm + ".md"), folder / "instructions.md"
        )

    def write(r):
        clips = {k: read(data / r[k]["video"], SAMPLED) for k in ("A", "B")}
        for arm, view in keys[r["pair_id"]].items():
            first = view["first"]
            second = "B" if first == "A" else "A"
            sheet = panel(arm, clips[first], clips[second], r["instruction"])
            path = out / arm / f"pair_{view['pos']:02}.jpg"
            if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise OSError(f"Cannot write {path}")

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, pairs))
    (out / "key64.json").write_text(json.dumps(keys, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    build(args.data, args.out)
