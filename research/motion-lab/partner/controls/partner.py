"""Run the archived Find Your Partner policies through the shared image bridge."""

import argparse
import csv
import hashlib
import itertools
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

GAME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GAME.parent / "controls"))
from benchmark import Bridge, observe, trial

PLANS = {
    "stationary": (0.5, 0.5),
    "passive": (0.5, 0.5),
    "final_angle": (0.65, 0.65),
    "one_direction": (0.65, 0.65),
    "one_turn": (0.65, 0.65),
    "pause_pixels": (0.65, 0.65),
    "two_turns": (0.65, 0.35),
    "tiny_motion": (0.52, 0.52),
}


def wheel(image):
    # Estimate the hub from its cream rim, then the angular direction
    # from the center of the gold pointer. Inputs are rendered RGB values.
    y, x = np.where((image == (255, 241, 207)).all(axis=-1))
    assert len(x) > 100
    cx, cy = x.mean(), y.mean()
    y, x = np.where((image == (255, 207, 84)).all(axis=-1))
    outer = (x - cx) ** 2 + (y - cy) ** 2 > 7**2
    assert outer.any()
    angle = np.arctan2(y[outer].mean() - cy, x[outer].mean() - cx)
    return angle


def read(image):
    boxes = [image[45:98, 55:140], image[45:98, 220:305], image[194:, 70:290]]
    return np.array([wheel(box) for box in boxes])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def pixel_difference(first, last):
    # Sum RGB differences over each robot's wheel window. This needs
    # neither wheel pointer segmentation nor angle decoding.
    diff = np.abs(first[47:95].astype(int) - last[47:95].astype(int))
    return np.array([diff[:, 55:140].sum(), diff[:, 220:305].sum()])


class Player:
    def __init__(self, policy):
        self.policy = policy
        self.images = []
        self.costs = None

    def act(self, t, images):
        self.images.append(images[-1])
        if t < 48:
            return PLANS[self.policy][t // 24]
        if self.policy == "stationary":
            return 0.5
        start, mid, final = self.images
        if self.policy == "passive":
            costs = np.zeros(2)
        elif self.policy == "pause_pixels":
            costs = pixel_difference(mid, final)
        elif self.policy == "tiny_motion":
            costs = pixel_difference(start, mid)
        elif self.policy == "final_angle":
            heading = read(final)
            costs = np.abs(wrap(heading[:2] - heading[2]))
        else:
            frames = [start, mid, final] if self.policy == "two_turns" else [start, mid]
            headings = np.stack([read(frame) for frame in frames])
            turns = wrap(np.diff(headings, axis=0))
            if self.policy == "one_direction":
                costs = (np.sign(turns[0, :2]) != np.sign(turns[0, 2])).astype(float)
            else:
                costs = (wrap(turns[:, :2] - turns[:, 2:]) ** 2).sum(axis=0)
        self.costs = costs.tolist()
        # Bay centers remain within a few pixels of these landmarks from
        # the first development image, far inside the catch tolerance.
        return (96 / 360, 264 / 360)[int(np.argmin(costs))]


def run(b, policy, seed, level, variant):
    spec = trial("handoff", seed, level, variant)
    player = Player(policy)
    moves, actions, checksums = [], [], []
    for t in (0, 24, 48):
        images, _ = observe(b, spec, actions)
        x = player.act(t, images)
        checksums.append(
            hashlib.sha256(b"".join(a.tobytes() for a in images)).hexdigest()
        )
        moves.append(x)
        actions.extend([x] * 24)
    result = b.call(spec, actions, [])["result"]
    return {
        "policy": policy,
        "seed": seed,
        "level": level,
        "variant": variant,
        "moves": moves,
        "costs": player.costs,
        "window_sha256": checksums,
        "result": result,
    }


def write(rows, out):
    cols = ("policy", "seed", "level", "variant")
    w = csv.writer(out, lineterminator="\n")
    w.writerow([*cols, "x0", "x24", "x48", "success", "error"])
    for row in rows:
        w.writerow(
            [
                *(row[k] for k in cols),
                *row["moves"],
                int(row["result"]["success"]),
                row["result"]["error"],
            ]
        )


def replay(bridge, seeds):
    for policy, seed, level in itertools.product(PLANS, seeds, (0, 1)):
        rows = [run(bridge, policy, seed, level, v) for v in (0, 1)]
        if policy == "passive":
            assert rows[0]["window_sha256"] == rows[1]["window_sha256"]
            assert rows[0]["result"]["partner"] != rows[1]["result"]["partner"]
        yield from rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    seeds = range(1001, 1021) if args.dev else range(920001, 920013)
    # The shared Node bridge resolves the handoff module next to itself.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "bridge.cjs"
        shutil.copyfile(GAME.parent / "bridge.cjs", path)
        shutil.copyfile(GAME / "handoff.js", path.with_name("handoff.js"))
        with Bridge(path) as bridge:
            write(replay(bridge, seeds), sys.stdout)
