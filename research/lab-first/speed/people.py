"""Select original three-way decisions from the OSF participant table."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EVENTS = ["Dice", "Teapot", "Match"]
SPEED = ["SM", "OS", "TL"]
STEP = np.log(2.3)


def build():
    with (ROOT / "cache/osf/ExportedMatlabDataset.csv").open() as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert len(rows) == 219
    chosen = []
    for r in rows:
        if r["Seriousness"] != "1" or int(r["TechProb"]) >= 3:
            continue
        trials = {}
        for t, key in enumerate(["SM", "OG", "TL"]):
            k = key + "_AV2_"
            event = EVENTS[int(r["video_" + key]) - 1]
            answer = int(r[k + "speedOption"]) - 2
            z = r[k + "factor"].replace(",", ".")
            factor = float(z)
            ok = (answer == 0 and factor == 1) or (answer != 0 and factor > 1)
            # Keep the unmodified factor entry, and flag inconsistent magnitudes.
            trials[event] = {
                "rate": t - 1,
                "answer": answer,
                "factor": factor,
                "usable": ok,
            }
        assert set(trials) == set(EVENTS)
        chosen.append(
            {
                "subject": len(chosen),
                "assignment": int(r["GroupCondition"]),
                "trials": trials,
            }
        )
    assert len(chosen) == 177
    return chosen


def records():
    import gzip

    return json.loads(gzip.decompress((ROOT / "responses.json.gz").read_bytes()))


def split():
    rows = records()
    rate = np.array([[r["trials"][e]["rate"] for e in EVENTS] for r in rows])
    answer = np.array([[r["trials"][e]["answer"] for e in EVENTS] for r in rows])
    magnitude = np.array(
        [
            [
                r["trials"][e]["factor"] if r["trials"][e]["usable"] else np.nan
                for e in EVENTS
            ]
            for r in rows
        ]
    )
    numeric = answer * np.log(magnitude) / STEP
    group = np.array([r["assignment"] for r in rows])
    fold = np.empty(len(rows), int)
    rng = np.random.default_rng(8162)
    for s in np.unique(group):
        ix = rng.permutation(np.flatnonzero(group == s))
        fold[ix] = np.arange(len(ix)) % 5
    return group, fold, rate, answer, numeric


def summary():
    _, _, rate, answer, num = split()
    out = {}
    for e, name in enumerate(EVENTS):
        values = {}
        for k in [-1, 0, 1]:
            mask = rate[:, e] == k
            vote = answer[mask, e]
            estimates = num[mask, e]
            values[str(k)] = {
                "n": int(mask.sum()),
                "counts": np.bincount(vote + 1, minlength=3).tolist(),
                "consistent_factor_count": int(np.isfinite(estimates).sum()),
                "median_numeric": float(np.exp(np.nanmedian(estimates) * STEP)),
                "normal": float(np.mean(vote == 0)),
            }
        out[name] = values
    return out


def save(name, obj, check):
    fn = ROOT / name
    if check:

        def eq(x, y):
            if isinstance(x, dict):
                assert x.keys() == y.keys()
                for k, v in x.items():
                    eq(v, y[k])
            else:
                np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-7)

        eq(obj, json.loads(fn.read_text()))
    else:
        fn.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    import gzip
    import sys

    if "--build" in sys.argv:
        r = build()
        (ROOT / "responses.json.gz").write_bytes(
            gzip.compress(json.dumps(r, allow_nan=False).encode(), mtime=0)
        )
    save("counts.json", summary(), "--check" in sys.argv)
