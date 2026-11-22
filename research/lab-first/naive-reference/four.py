"""Do 1 or 3 measured click times per instruction improve selection on a fixed display?"""

import csv
import json
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from evaluate import win


def extract():
    with ZipFile("sources/Data lme4 models.zip") as z:
        data = list(
            csv.DictReader(StringIO(z.read("Data lme4 models/RT_data.csv").decode()))
        )
    out = np.full((4, 8, 40, 2), np.nan)
    for r in data:
        idx = (
            "ABCD".index(r["CONDITION"]),
            int(r["ITEM"][1:]) - 1,
            int(r["Subject"][1:]) - 1,
            int(r["ADJ"]),
        )
        assert np.isnan(out[idx])
        out[idx] = float(r["RT"])
    assert np.array_equal(np.isnan(out[:, :, :, 0]), np.isnan(out[:, :, :, 1]))
    assert np.isfinite(out).sum() == 2510
    np.save("data/times.npy", out)


def main():
    t = np.load("data/times.npy")
    # Each person saw both wordings for each display. Use their independent
    # within-person differences at evaluation, but single-exposure probes.
    diff = t[..., 0] - t[..., 1]  # positive means adding color speeds the response
    d = {}

    def add(name, x):
        d.setdefault(name, []).append(x)

    rng = np.random.default_rng(5181)
    for _ in range(500):
        train, probe, test = np.split(rng.permutation(40), [10, 25])
        y = np.nanmean(diff[:, :, train], axis=-1)
        # Leave one item index out across all conditions. Historical labels
        # on the other displays give the mean benefit within a condition.
        pred = (y.sum(axis=1, keepdims=True) - y) / 7
        test_t = np.nanmean(t[:, :, test, :], axis=2)
        base = test_t[..., 0]
        gap = base - test_t[..., 1]

        def record(key, take):
            add(key, base - take * gap)

        record("color_rule", np.array([1, 1, 1, 0])[:, None])
        record("no_adj", 0)
        record("always_adj", 1)
        record("other_displays", win(pred, 0))
        for k in [1, 3]:
            # Pilot the two descriptions with disjoint sets of k people.
            x = t[:, :, probe, :]
            real = np.isfinite(x[:, :, :, 0])
            pick = np.argsort(
                rng.random(size=(50, *real.shape)) + 10 * (~real), axis=-1
            )[..., : 2 * k]
            v0 = np.take_along_axis(x[None, ..., 0], pick[..., :k], axis=-1)
            v1 = np.take_along_axis(x[None, ..., 1], pick[..., k:], axis=-1)
            z = (v0 - v1).mean(axis=-1)
            assert np.isfinite(z).all()
            record("pilot" + str(k), win(z, 0).mean(axis=0))
            record("blend" + str(k), win(10 * pred + k * z, 0).mean(axis=0))
    result = {}
    for group, mask in [("4 options", slice(0, 1)), ("all", slice(None))]:
        stats = {}
        values = {k: np.mean(m, axis=0)[mask] for k, m in d.items()}
        boot = np.random.default_rng(872).integers(8, size=(5000, 8))
        for k, v in values.items():
            gain = (values["color_rule"] - v).mean(axis=0)
            stats[k] = {
                "heldout_ms": float(v.mean()),
                "faster_ms": [
                    float(gain.mean()),
                    *np.percentile(gain[boot].mean(axis=1), [2.5, 97.5]).tolist(),
                ],
            }
        result[group] = {
            "n": int(np.isfinite(t[mask]).sum()),
            "median_ms": float(np.nanmedian(t[mask])),
            "models": stats,
        }
    result["by_condition"] = {
        k: {
            "avg_time_ms": np.nanmean(x, axis=(0, 1)).tolist(),
            "adj_wins": int(np.sum(np.nanmean(x[..., 1] - x[..., 0], axis=-1) < 0)),
        }
        for k, x in zip("ABCD", t)
    }
    Path("results/four.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["4 options"])


if __name__ == "__main__":
    import sys

    if "extract" in sys.argv:
        extract()
    else:
        main()
