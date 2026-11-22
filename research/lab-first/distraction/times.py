"""Reconstruct complete-page timing from logged transitions between image positions."""

import numpy as np, json


def summary(d, ix):
    t = d["seconds"][ix]
    blank = d["empty"][ix]
    return dict(
        n=len(t),
        workers=len(set(d["worker"][ix])),
        empty=int(blank.sum()),
        empty_assignment=int(d["empty_assignment"][ix].sum()),
        percentiles=np.percentile(t, [0, 10, 50, 90, 100]).tolist(),
        median_marked=float(np.median(t[~blank])),
        median_empty=float(np.median(t[blank])),
        practical={str(s): int(((t <= s) & ~blank).sum()) for s in [1, 2, 3, 5, 10]},
        completed={str(s): int((t <= s).sum()) for s in [1, 2, 3, 5, 10]},
    )


def main():
    d = dict(np.load("timing.npz"))
    assert d["seconds"].min() >= 0
    ix = np.ones(len(d["seconds"]), bool)
    first = d["first_assignment"]
    pos = d["position"] == 1
    out = {}
    for name, mask in [
        ("all", ix),
        ("original_wave", d["wave"] == 1),
        ("new_wave", (d["wave"] == 2) & ~d["returning"]),
        ("cohort", d["selected"] & ~d["returning"]),
    ]:
        res = {}
        for s, group in [
            ("all", ix),
            ("first_photo", pos & first),
            ("later_photos_first_assignment", ~pos & first),
            ("repeat_worker", ~first),
        ]:
            subset = mask & group
            if subset.any():
                res[s] = summary(d, subset)
        subset = mask & pos & first
        res["instruction_seconds_p10_median_p90"] = np.percentile(
            d["instruction_secs"][subset], [10, 50, 90]
        ).tolist()
        out[name] = res
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
