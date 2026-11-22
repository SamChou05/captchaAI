"""Measure an audio-only shortcut in the published temporal-shift construction."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from known_data import MS


def shifted(audio, offset):
    # The authors' code adds silence for delays. For advances it trims the
    # start AND end, shortening the track by twice the shift. Pad that end
    # with silence to represent playback to the end of the untrimmed video.
    n = abs(offset) * 16
    if offset > 0:
        return np.pad(audio[:-n], (n, 0))
    return np.pad(audio[n:-n], (0, 2 * n))


def features(signal):
    # Leading and trailing quiet measured in 10ms bins, using a -40dB
    # amplitude threshold relative to the loudest bin.
    length = len(signal) // 160
    power = (signal[: length * 160].reshape(-1, 160) ** 2).mean(axis=1)
    nonquiet = np.flatnonzero(power >= max(1e-12, power.max() * 1e-4))
    if not len(nonquiet):
        return [length / 100, length / 100]
    return [float(nonquiet.min() / 100), float((length - 1 - nonquiet.max()) / 100)]


def inspect(file):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(file),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    audio = np.frombuffer(raw, np.float32)
    return {
        "id": file.stem,
        "scores": {str(ms): features(shifted(audio, ms)) for ms in MS},
    }


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool, open("edges.jsonl", "w") as out:
        for row in pool.map(inspect, sorted(Path("known").glob("*.mp4"))):
            print(json.dumps(row), file=out)
