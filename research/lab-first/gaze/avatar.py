"""Tabulate human choices for known rendered gaze orientations in Experiment 4."""

import hashlib
import io
import json
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source import ROOT, SRC

URL = "https://osf.io/download/4wy8p/"
HASH = "ab276380c28fd97e72eec1b4a5fccd6da3d6d30da3cc2aa6abeccc377d672c32"


def data():
    SRC.mkdir(parents=True, exist_ok=True)
    path = SRC / "avatar.zip"
    if not path.exists():
        with urlopen(URL, timeout=50) as r:
            blob = r.read()
        assert hashlib.sha256(blob).hexdigest() == HASH
        path.write_bytes(blob)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HASH
    with ZipFile(path) as z:
        return [
            loadmat(io.BytesIO(z.read(name)))
            for name in (
                "Exp4_normal_students_20s.mat",
                "Exp4_normal_adults_20_50s.mat",
            )
        ]


def run():
    cohorts = data()

    def get(name):
        return np.concatenate([c[name] for c in cohorts], axis=-1)

    eyes = np.array([-24, -12, -6, 0, 6, 12, 24])
    head = np.array([-15, 0, 15])
    right = get("resp_catR_all")
    assert right.shape == (7, 3, 51) and np.all(right + get("resp_catL_all") == 8)
    rates = right.mean(axis=2) / 8
    times = get("resp_rt_all")
    e = get("ActualSstimGaze_all")
    h = get("ActualHeadOrientation_all")
    assert np.array_equal(eyes, np.unique(e)) and np.array_equal(head, np.unique(h))
    times_by = [
        [float(np.median(times[(e == g) & (h == angle)])) for angle in head]
        for g in eyes
    ]
    # Reflect negative gaze onto positive so the columns mean head opposite,
    # straight or aligned relative to the target direction (viewer perspective).
    by_person = (right[4].astype(float) + 8 - right[2, ::-1]) / 16
    success = by_person.mean(1)
    rng = np.random.default_rng(8606)
    draw = rng.integers(51, size=(4000, 51))
    gap = by_person[1] - by_person[2]
    # Pose ranking from people in another cohort at +/-12 degrees.
    s = cohorts[0]["resp_catR_all"].astype(float)
    p = (s[5] + 8 - s[1, ::-1]) / 16
    training = p.mean(1)
    evaluation = by_person[:, 25:].mean(1)
    out = {
        "eye_angles": eyes.tolist(),
        "head_angles": head.tolist(),
        "right_fraction": rates.tolist(),
        "median_seconds": np.median(times),
        "median_by_cell": times_by,
        "success_abs6_head_opposite_frontal_aligned": success.tolist(),
        "frontal_minus_aligned_abs6": [
            float(gap.mean()),
            *np.quantile(gap[draw].mean(1), [0.025, 0.975]).tolist(),
        ],
        "student_abs12_policy_rates": training.tolist(),
        "adult_abs6_test_rates": evaluation.tolist(),
    }
    (ROOT / "avatar.json").write_text(json.dumps(out, indent=2))
    print(ROOT / "avatar.json")


if __name__ == "__main__":
    run()
