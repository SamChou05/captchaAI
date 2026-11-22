"""Extract DA3-Large-1.1 poses for ACaM and the WorldReward training clips."""

import argparse
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose.extract import camera, decode

from cohort import table, world_train

WORLD_FRAMES = (0, 6, 12, 19, 25, 31)


def windows(item):
    path, meta = item
    last = meta["nframes"] - 1
    prefix = min(last, round(31 / 15 * meta["fps"]))
    ranges = [[round(k * t / 7) for k in range(8)] for t in (last, prefix)]
    unique = sorted(set(ranges[0] + ranges[1]))
    images = decode(path, unique)
    return images[[[unique.index(j) for j in view] for view in ranges]]


def main(directory, world, weights, device):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    clips = table(directory / "syn_video_test.jsonl")
    meta = table(directory / "flow.jsonl")
    weights.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(5) as pool:
        infer = camera(weights, temp, "large", device)
        jobs = [(directory / q["image"], m) for q, m in zip(clips, meta, strict=True)]
        values = []
        for block in batched(jobs, 12):
            futures = [pool.submit(windows, job) for job in block]
            for batch in batched(futures, 4):
                frames = np.concatenate([job.result() for job in batch])
                values.extend(infer(frames).reshape(-1, 2, 8, 9))
        np.save(directory / "acam_poses.npy", np.array(values))
        values = []
        paths = [path for _, _, path, _ in world_train(world)]
        for block in batched(paths, 12):
            futures = [pool.submit(decode, path, WORLD_FRAMES) for path in block]
            for batch in batched(futures, 2):
                values.extend(infer(np.stack([job.result() for job in batch])))
        np.save(directory / "world_poses.npy", np.array(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("worldreward", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--device", default="mps")
    a = parser.parse_args()
    main(a.directory, a.worldreward, a.weights, a.device)
