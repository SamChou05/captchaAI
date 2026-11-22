"""Render a 12-direction panel per assigned listener and condition; fit no behavioral labels."""

import csv
import hashlib

import numpy as np
from scipy.io import wavfile

from fetch import ROOT, rows
from render import FS, GRID, features, render

# The first two methods use fixed zero thresholds: left louder, left earlier.
# Extra test renders assess dependence on source, EQ, gap.
CASES = {
    "named": {},
    "ear_specific": {"mode": "stereo"},
    "common_mat": {"mode": "common"},
    "no_eq": {"mode": "none"},
    "new_source": {"seed": 590},
    "trimmed": {},
}


def key(r):
    return r["participant"], r["hrtf_file"], r["headphones_eq"], int(r["azi_target"])


def main(gap_ms):
    folder = ROOT / f"gap{gap_ms}"
    folder.mkdir(exist_ok=True)
    audio = folder / "audio"
    audio.mkdir(exist_ok=True)
    panel = sorted({key(r) for r in rows()})
    assert len(panel) == 432
    participant, donor, _, angle = map(np.array, zip(*panel))
    test = {k: [] for k in CASES}
    train = []
    train_grid = []
    hashes = []
    for i, (_, h, e, a) in enumerate(panel):
        for mode, kw in CASES.items():
            x = render(h, e, a, gap_ms=gap_ms, **kw)
            if mode == "trimmed":
                x = x[: 14400 + 96 * gap_ms]

            if mode == "named":
                path = audio / f"{i:03d}.wav"
                assert np.max(np.abs(x)) < 1
                wavfile.write(path, FS, x)
                sr, x = wavfile.read(path)
                assert sr == FS and x.shape == (16830 + 96 * gap_ms, 2)
                hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            test[mode].append(features(x))
    for p, h, e in sorted({key[:3] for key in panel}):
        for az, el in GRID:
            train.append(features(render(h, e, az, el, seed=570, gap_ms=gap_ms)))
            train_grid.append((p, h, az, el))
    train_person, train_donor, train_az, train_el = map(np.array, zip(*train_grid))
    locations = np.column_stack([train_az, train_el])
    train = np.array(train)
    methods = {}
    for mode, x in test.items():
        x = np.array(x)
        methods[mode + "_ild_db"] = x[:, 0]
        methods[mode + "_itd_us"] = x[:, 1]

    # 1-nearest neighbor on separately rendered synthetic samples.
    # Exclude both held-out donor and held-out listener EQ, including their other condition.
    # Known full-sphere 33-way grid, labeled only by the requested machine direction.
    for method, indices in [("binaural", slice(0, 2)), ("spectral", slice(None))]:
        prediction = []
        for i, x in enumerate(test["named"]):
            keep = (train_donor != donor[i]) & (train_person != participant[i])
            features_train = train[keep, indices]
            scale = features_train.std(axis=0)
            assert np.all(scale > 0)
            distance = np.sum(((features_train - x[indices]) / scale) ** 2, axis=1)
            prediction.append(locations[keep][np.argmin(distance)])
        methods[method + "_azimuth"], methods[method + "_elevation"] = np.array(
            prediction
        ).T

    with (folder / "panel.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "wav",
                "sha256",
                "participant",
                "hrtf_file",
                "headphones_eq",
                "azi_target",
                *methods,
            ]
        )
        for i, combination in enumerate(panel):
            writer.writerow(
                [
                    f"audio/{i:03d}.wav",
                    hashes[i],
                    *combination,
                    *(p[i] for p in methods.values()),
                ]
            )
    side = np.sign(np.sin(np.deg2rad(angle)))
    mask = angle % 180 != 0
    print("off-midline combinations", int(mask.sum()))
    for name, feat in methods.items():
        if name.endswith(("_db", "_us")):
            print(name, int(np.sum((side * np.sign(feat) > 0) & mask)))


if __name__ == "__main__":
    for gap in (0, 100):
        main(gap)
