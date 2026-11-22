"""Retiming proxy for the single illustrated NTT jump and its published examples."""

import json
import sys

import cv2
import numpy as np
import torch

from jump_inputs import MOVIE, ROOT, C
from official import run_one, setup

CASES = {
    (1.0, 1.0): (57, 90),
    (0.5, 0.5): (216, 282),
    (0.5, 2.01): (440, 481),
    (2.01, 0.5): (615, 656),
    (2.01, 2.01): (790, 806),
    (1.19, 1.0): (915, 945),
}


def decode():
    cap = cv2.VideoCapture(str(C / MOVIE))
    pool = []
    for i in range(945):
        ok, v = cap.read()
        assert ok
        # interior of the black stimulus rectangle, excluding all legends.
        frame = v[92:507, 453:746, 0]
        pool.append(cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA))
    cap.release()
    return {k: np.array(pool[i:j]) for k, (i, j) in CASES.items()}


def warp(ref, a, d):
    times = np.arange(1, int(np.floor(16.5 / a + 16.5 / d)) + 1)
    index = (
        np.where(times <= 16.5 / a, 2 * a * times, 33 + 2 * d * (times - 16.5 / a)) - 1
    )
    return ref[np.rint(index).astype(int).clip(0, 65)]


def score(frames, model, config, device):
    k = 66 - len(frames)
    pixels = np.pad(frames, ((k // 2, k - k // 2), (0, 0), (0, 0)), mode="edge")
    arr = torch.tensor(pixels).float()[None] / 255
    mean = torch.tensor(config["mean"])[:, None, None, None]
    std = torch.tensor(config["std"])[:, None, None, None]
    value = run_one(
        model, {"fps": 30, "pixel_values": (arr - mean) / std}, config, device
    )
    return value["speed"]


@torch.inference_mode()
def main(device):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model, config = setup(device, True)
    data = decode()
    source = data[0.5, 0.5]
    output = []
    factors = np.load(ROOT / "jump_ratings.npz")["grid"]
    for a in factors:
        for d in factors:
            new = warp(source, a, d)
            estimate = score(new, model, config, device)
            obs = {"ascent": a, "descent": d, "frames": len(new), "estimate": estimate}
            if (a, d) in data:
                old = data[a, d]
                assert len(old) == len(new)
                obs.update(
                    source_estimate=score(old, model, config, device),
                    reconstruction_cosine=float(
                        np.sum(old.astype(float) * new)
                        / (np.linalg.norm(old) * np.linalg.norm(new))
                    ),
                )
            output.append(obs)
        print(len(output), flush=True)
    (ROOT / "jump_model.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cpu")
