"""Adjust the paired speed contrast for persistent differences between respondents."""

from itertools import combinations

import numpy as np

from data import dataset, groups, save


def contrasts(d):
    ids = d["who"]
    qty = d["position"]
    key = d["first_item"]
    t = d["sec"]
    c = d["choice"]
    records = []
    for code, ix in d["groups"].items():
        if len(ix) < 3:
            continue
        picks = list(combinations(ix, 2))
        for a, b in picks:
            if ids[a] > ids[b]:
                a, b = b, a
            ref = [j for j in ix if j != a and j != b]
            y = np.mean(c[a] == c[ref]) - np.mean(c[b] == c[ref])
            assert key[a] == key[b] and ids[a] != ids[b]
            records.append(
                (
                    key[a],
                    ids[a],
                    ids[b],
                    code,
                    max(qty[a], qty[b]),
                    t[a],
                    t[b],
                    y,
                    1 / len(picks),
                )
            )
    return np.array(records)


def models(data):
    info = {}
    for cutoff in (5.0, 10.0):
        for name, mask in [("all", data[:, 4] > 0), ("first20", data[:, 4] <= 20)]:
            frame = data[mask]
            cohort = frame[:, 0]
            _, person = np.unique(frame[:, 1:3], axis=0, return_inverse=True)
            diff = (frame[:, 5] <= cutoff).astype(float) - (frame[:, 6] <= cutoff)
            target = frame[:, 7]
            weight = frame[:, 8]
            ix, w = groups(cohort)

            def reduce(values, person=person, weight=weight):
                totals = np.bincount(person, weights=weight * values) / np.bincount(
                    person, weights=weight
                )
                return values - totals[person]

            x = reduce(diff)
            y = reduce(target)
            num = np.bincount(ix, weights=x * y * weight)
            den = np.bincount(ix, weights=x * x * weight)
            boot = (w @ num) / (w @ den)
            info[f"{int(cutoff)}_{name}"] = {
                "subjects": len(np.unique(frame[:, 1:3])),
                "items": len(set(frame[:, 3])),
                "schedules": len(num),
                "dyads": len(set(person)),
                "difference": num.sum() / den.sum(),
                "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            }
    return info


def sensitivity():
    d = dataset("test")
    who = d["who"]
    early = d["position"] <= 20
    ts = np.log(d["sec"])
    raters = np.unique(who)
    effects = []
    matched = [
        x
        for x in d["groups"].values()
        if len(x) >= 2 and early[x].any() and (~early[x]).any()
    ]
    for u in raters:
        dif = []
        for ids in matched:
            k = np.array([j for j in ids if who[j] != u], int)
            a = k[early[k]]
            b = k[~early[k]]
            if len(a) and len(b):
                dif.append(ts[a].mean() - ts[b].mean())
        effects.append(np.mean(dif))
    k = len(raters)
    actual = np.mean(
        [np.mean(ts[x][early[x]]) - np.mean(ts[x][~early[x]]) for x in matched]
    )
    se = np.sqrt((k - 1) / k * np.sum((effects - np.mean(effects)) ** 2))
    return {
        "items": len(matched),
        "ratio": float(np.exp(actual)),
        "leave_subject_out_range": np.exp([min(effects), max(effects)]).tolist(),
        "jackknife95": np.exp(actual + np.array([-1, 1]) * 2.120 * se).tolist(),
    }


if __name__ == "__main__":
    results = {
        "raw_speed_adjusted": models(contrasts(dataset("main"))),
        "test_matched_time": sensitivity(),
    }
    save("adjustment.json", results)
    print(results)
