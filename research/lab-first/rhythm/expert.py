"""Compare crowd and algorithm grids to published corpus references on matched clips."""

import argparse
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare import csvrows, f1, region
from summarize import bootstrap


def trackers(root, subset):
    out = []
    for key in ("algorithm_beats", "beat_this_algorithm_beats"):
        by = defaultdict(list)
        for r in csvrows(root / "data/stage_inputs" / subset / f"{key}.csv"):
            by[Path(r["wav"]).stem].append(float(r["beat_time_s"]))
        out.append({k: np.array(v) for k, v in by.items()})
    return out


def prefix_score(t, b):
    # Only evaluate the observed span, including 70ms at its boundaries.
    observed = region(b, t[0] - 0.07, t[-1] + 0.070001)
    return f1(t, observed)


def run(root, bt, tc):
    meta = json.loads((root / "config/gt_source_map_canonical240.json").read_text())
    ann = zipfile.ZipFile(bt)
    tap = zipfile.ZipFile(tc)
    by = defaultdict(list)
    for name in ann.namelist():
        if name.endswith(".beats"):
            by[Path(name).stem.removeprefix("ballroom_")].append(name)
    mm, bthis = trackers(root, "canonical240")

    def late(arr):
        return region(arr, 10, 25)

    results = []
    manual = []
    for stem, r in meta.items():
        files = by[stem]
        if len(files) != 1 or stem not in mm or stem not in bthis:
            continue
        if r["source_label"] not in ("ballroom_expert", "beat_this_upstream"):
            continue
        ref = np.loadtxt(io.BytesIO(ann.read(files[0])), usecols=0) - r["clip_offset_s"]
        crowd = np.loadtxt(
            root / f"data/annotations/canonical240/{stem}.beats", usecols=0
        )
        targets = {"crowd": crowd, "madmom": mm[stem], "beat_this": bthis[stem]}
        vals = {k: f1(late(v), late(ref)) for k, v in targets.items()}
        results.append(dict(stem=stem, corpus=r["corpus"], **vals))
        if r["corpus"] != "tapcorrect":
            continue
        path = next(
            i for i in tap.namelist() if i.endswith(f"/{stem}/01-original_taps.csv")
        )
        raw = (
            np.loadtxt(io.BytesIO(tap.read(path)), delimiter=",", usecols=0)
            - r["clip_offset_s"]
        )
        corrected = (
            np.loadtxt(
                io.BytesIO(tap.read(path.replace("01-original", "03-fully_corrected"))),
                delimiter=",",
                usecols=0,
            )
            - r["clip_offset_s"]
        )
        assert np.allclose(late(ref), late(corrected))
        vals["original_taps"] = f1(late(raw), late(ref))
        early = region(raw, 0, 10)
        for k in [1, 2, 4]:
            t = early[:k]
            assert len(t) == k
            scores = [prefix_score(t, v) for v in [mm[stem], bthis[stem]]]
            vals["prefix" + str(k)] = [vals["madmom"], vals["beat_this"]][
                np.argmax(scores)
            ]
        manual.append(dict(stem=stem, **vals))

    def summary(data, names):
        arr = np.array([[q[k] for k in names] for q in data])
        w = bootstrap(np.arange(len(arr)))
        diff = arr - arr[:, 0, None]
        return {
            "n": len(data),
            "means": dict(zip(names, arr.mean(0))),
            "versus_first": dict(
                zip(
                    names,
                    np.vstack(
                        [diff.mean(0), np.quantile(w @ diff, [0.025, 0.975], axis=0)]
                    ).T.tolist(),
                )
            ),
        }

    names = ["madmom", "beat_this", "crowd"]
    out = {
        "matched": summary(results, names),
        "tapcorrect": summary(
            manual, [*names, "original_taps", "prefix1", "prefix2", "prefix4"]
        ),
        "by_corpus": {
            c: summary([r for r in results if r["corpus"] == c], names)
            for c in sorted({r["corpus"] for r in results})
        },
    }
    mm, bthis = trackers(root, "globalmood200")
    out["published_consensus_check"] = {}
    for name, guess in [("madmom", mm), ("beat_this", bthis)]:
        vals = []
        for stem in sorted(bthis):
            target = np.loadtxt(
                root / f"data/annotations/globalmood200/{stem}.beats", usecols=0
            )
            vals.append(f1(late(target), late(guess[stem])))
        out["published_consensus_check"][name] = np.mean(vals)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("GlobalTap-main"))
    ap.add_argument("--bt", type=Path, default=Path("btann.zip"))
    ap.add_argument("--tc", type=Path, default=Path("tc.zip"))
    print(json.dumps(run(**vars(ap.parse_args())), indent=2))
