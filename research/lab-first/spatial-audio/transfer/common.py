"""Source reconstruction utilities and prespecified neutral sentence subset."""

import os
from pathlib import Path

import numpy as np
from fetch import read_logs

RATE = int(os.environ.get("RENDER_RATE", "48000"))

# Excluded after reviewing the original transcripts without their pointing responses.
EXCLUDED_IDS = """
01_07 02_02 02_07 02_08 03_02 03_08 04_06 04_07 05_02 05_03 05_09
06_07 06_10 07_07 08_04 08_07 09_01 09_02 09_10 10_08 11_02 11_06 11_10
12_04 12_05 12_09 13_06 13_07 13_09 14_01 15_10 16_07 18_02 18_07 18_08
19_01 19_03 19_05 19_08 20_02 21_01 21_02 22_02 22_05 22_10 23_05 23_07
24_06 24_09 25_03 25_09 26_09 27_04 28_04 28_07 28_09 28_10 30_02 30_06
31_03 31_06 31_10 32_06 33_02 34_01 35_06 38_05 39_02 39_07 39_08 40_04
40_05 41_02 44_06 44_08 45_01 45_05 47_06 49_04 51_02 51_08 52_07 52_08
53_05 56_10 57_03 57_05 58_08 59_02 59_06 62_01 62_05 63_03 63_06 64_10
65_06 65_10 66_10 69_10 70_03 70_04 70_07 72_07
49_08 42_06 37_05 14_10 08_08 57_04 47_09 54_07 57_10 24_02 36_10 47_03 71_10
"""
EXCLUDE = set(EXCLUDED_IDS.split())


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def cart(az, el):
    a, e = np.deg2rad(az), np.deg2rad(el)
    return np.stack((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)), axis=-1)


def angle(x, y):
    return np.rad2deg(np.arccos(np.clip(np.sum(x * y, axis=-1), -1.0, 1.0)))


GRID = np.array([(a, e) for a in range(0, 360, 40) for e in range(-60, 61, 30)])
DIRECTIONS = cart(*GRID.T)
GRID_INDEX = {tuple(pair): i for i, pair in enumerate(GRID)}


def indices(source):
    # Follow the renderer's float32 positions, float64 query, float32 angular distances and argsort.
    pos = cart(*source[:, :2].astype(np.float32).T)
    return np.array(
        [
            np.argsort(np.arccos(np.clip(pos.dot(tgt), -1, 1)).astype(np.float32))[0]
            for tgt in DIRECTIONS
        ]
    )


def filter_path(num):
    return f"pp{num}_HRIRs_measured.sofa"


def annotated():
    for r in read_logs():
        if not r["winner_id"].startswith("pp"):
            continue
        base = Path(r["file"]).stem
        r["voice"] = base[:2]
        r["sentence"] = base[2:]
        r["head"] = int(r["winner_id"].split("_")[0][2:])
        r["index"] = GRID_INDEX[(float(r["target_az"]), float(r["target_el"]))]
        yield r


def evaluation_rows():
    return [
        r for r in annotated() if r["method"] == "eu" and r["sentence"] not in EXCLUDE
    ]


def rows():
    lookup = {}
    for r in annotated():
        if r["method"] not in ["g", "u"]:
            continue
        lookup.setdefault((r["listener"], r["index"]), {})[r["method"]] = r
    assert len(lookup) == 720
    out = []
    for _, pair in sorted(lookup.items()):
        v = [pair["g"], pair["u"]]
        if all(r["sentence"] not in EXCLUDE for r in v):
            out.extend(v)
    return out
