"""Read scripts and verified retained audio from E-VOC task 3."""

import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


def norm(w):
    return re.sub("[^a-z]", "", w.lower())


def clips():
    out = {}
    with Path("evoc.csv").open() as f:
        for r in csv.DictReader(f):
            item = r["audio_path"].removeprefix("data/task3_emphasis/")
            out[item] = r["Sentence"]
    assert len(out) == 1440
    return sorted(out.items())


def audio(key):
    x, sr = sf.read(Path("evoc") / key)
    assert x.ndim == 1 and np.isfinite(x).all()
    length = len(x) / sr
    x = soxr.resample(x, sr, 16000)
    if np.abs(x).max() > 0:
        x = x / np.abs(x).max()
    return x.astype(np.float32), length
