"""Offline interface to the research motion-lab renderer; no game imports."""

import argparse
import base64
import csv
import io
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from policy import Player

PATH = Path(__file__).resolve().parents[1] / "bridge.cjs"
GAMES = ("handoff", "ferry", "signal")


class Bridge:
    def __init__(self, path=PATH):
        env = os.environ.copy()
        env.setdefault("NODE_PATH", "/private/tmp/motion-deps/node_modules")
        self.proc = subprocess.Popen(
            ["node", str(path)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=path.parent,
        )

    def call(self, trial, actions, ticks):
        req = dict(trial, actions=actions, frames=ticks)
        self.proc.stdin.write(json.dumps(req, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"bridge closed: {self.proc.poll()}")
        out = json.loads(line)
        if "error" in out:
            raise RuntimeError(str(out["error"]))
        assert len(out["images"]) == len(ticks)
        return out

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def frame(encoded):
    data = base64.b64decode(encoded.split(",")[-1])
    image = Image.open(io.BytesIO(data)).convert("RGB")
    assert image.size == (360, 240), image.size
    return image


def trial(game, seed, level, variant):
    return {"game": game, "seed": seed, "level": level, "variant": variant}


def observe(bridge, run, actions):
    t = len(actions)
    assert t in (0, 24, 48)
    ticks = [max(0, t - i) for i in (8, 4, 0)]
    # Reuse the rendering of tick zero for its two duplicate copies.
    out = bridge.call(run, actions, sorted(set(ticks)))
    assert out.get("result") is None
    images = [np.array(frame(s)) for s in out["images"]]
    if t == 0:
        images *= 3
    return images, out["instruction"]


POLICIES = ("fixed", "follow", "predict")


def run(bridge, game, policy, seed, level, variant):
    spec = trial(game, seed, level, variant)
    player = Player(game, policy)
    moves = []
    actions = []
    for t in (0, 24, 48):
        frames, instruction = observe(bridge, spec, actions)
        x = player.decide(t, frames, instruction)
        moves.append(x)
        actions.extend([x] * 24)
    outcome = bridge.call(spec, actions, [])["result"]
    assert isinstance(outcome["success"], bool)
    return dict(**spec, policy=policy, moves=moves, result=outcome)


METRICS = {"handoff": "error", "ferry": "strain", "signal": "landingError"}


def write(rows, out):
    keys = ("game", "policy", "seed", "level", "variant")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*keys, "x0", "x24", "x48", "success", "metric", "value"])
    for row in rows:
        score = row["result"]
        metric = METRICS[row["game"]]
        writer.writerow(
            [
                *(row[k] for k in keys),
                *row["moves"],
                int(score["success"]),
                metric,
                score[metric],
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    seeds = range(1001, 1021) if args.dev else range(910001, 910013)
    with Bridge() as bridge:
        specs = itertools.product(GAMES, POLICIES, seeds, range(2), range(2))
        write((run(bridge, *spec) for spec in specs), sys.stdout)
