"""Exact triplet contrasts and descriptive within-person changes in time."""

from collections import defaultdict

import numpy as np

from data import BUDGETS, dataset, mean_estimate, save


def conditions(d):
    p, t = d["position"], d["sec"]
    out = {
        "first_vs_later": (p == 1, p > 1),
        "first5_vs_after20": (p <= 5, p > 20),
        "first20_vs_last": (p <= 20, p > 200),
        "first20_vs_after20": (p <= 20, p > 20),
    }
    for threshold in BUDGETS:
        for name, subset in [
            ("first", p == 1),
            ("first20", p <= 20),
            ("after20", p > 20),
            ("all", np.ones(len(p), bool)),
        ]:
            out[f"within_{threshold}_{name}"] = (
                subset & (t <= threshold),
                subset & (t > threshold),
            )
    return out


def metric(rows):
    if len(rows) == 0:
        return {"items": 0, "comparisons": 0, "clusters": 0}
    x = np.array(rows)
    a = x[:, 0]
    b = x[:, 1]
    item = x[:, 2]
    return {
        "items": len(x),
        "comparisons": int(x[:, 3].sum()),
        "first_mean": float(a.mean()),
        "second_mean": float(b.mean()),
        "difference": mean_estimate(a - b, item),
    }


def matched(d):
    # Each comparison's independent panel excludes BOTH people under comparison.
    timing = defaultdict(list)
    scores = defaultdict(list)
    c = d["choice"]
    sec = d["sec"]
    cond = conditions(d)
    for item, idx in d["groups"].items():
        if len(idx) < 2:
            continue
        ix = np.array(idx)
        # Cluster highly repeated sampling schedules together. If this item links
        # different schedules, use a unique negative cluster identifier for the item.
        schedule = d["first_item"][ix]
        unit = int(schedule[0]) if len(set(schedule)) == 1 else -int(item) - 1
        for key, (left, right) in cond.items():
            lo = ix[left[ix]]
            hi = ix[right[ix]]
            if not len(lo) or not len(hi):
                continue
            if not key.startswith("within"):
                timing[key].append(
                    [
                        np.log(sec[lo]).mean(),
                        np.log(sec[hi]).mean(),
                        unit,
                        len(lo) * len(hi),
                    ]
                )
            if len(ix) < 3:
                continue
            vals = []
            for a in lo:
                for b in hi:
                    people = ix[(ix != a) & (ix != b)]
                    vals.append(
                        [np.mean(c[people] == c[a]), np.mean(c[people] == c[b])]
                    )
            scores[key].append([*np.mean(vals, axis=0), unit, len(vals)])
    return {
        k: {"log_time": metric(timing[k]), "same_reference": metric(scores[k])}
        for k in cond
    }


def paired(d):
    who = d["who"]
    p = d["position"]
    std = d["standard"]
    tm = d["sec"]
    peer = d["peer"]
    outcomes = defaultdict(list)
    defaultdict(list)
    for r in np.unique(who):
        use = (who == r) & std
        one = use & (p == 1)
        late = use & (p > 200)
        if not np.any(late):
            continue
        start = d["first_item"][one][0]

        def emit(k, a, b, start=start):
            outcomes[k].append([a, b, start, 1])

        # Compare typical late trial for this participant against their first rating.
        emit("log_time_ratio", np.log(tm[one][0]), np.log(np.median(tm[late])))
        emit("late_faster", float(tm[one][0] > np.median(tm[late])), 0.0)
        for k in BUDGETS:
            emit(f"timely_{k}", float(tm[one][0] <= k), np.mean(tm[late] <= k))
        if np.isfinite(peer[one]).all() and np.isfinite(peer[late]).any():
            linked = late & np.isfinite(peer)
            emit("agreement", peer[one][0], np.mean(peer[linked]))
            for k in BUDGETS:
                emit(
                    f"joint_{k}",
                    peer[one][0] * (tm[one][0] <= k),
                    np.mean(peer[linked] * (tm[linked] <= k)),
                )
    out = {}
    for k, x in outcomes.items():
        arr = np.array(x)
        out[k] = {
            "people": len(x),
            "first": float(arr[:, 0].mean()),
            "late": float(arr[:, 1].mean()),
            "difference": mean_estimate(arr[:, 0] - arr[:, 1], arr[:, 2]),
        }
    return out


def raw_agreement(d):
    p = d["position"]
    sec = d["sec"]
    q = d["peer"]
    mask = (p == 1) & np.isfinite(q)
    out = {}
    for t in [2, 5, 10, 1e8]:
        eligible = mask & (sec <= t)
        out[str(int(t))] = {
            "n": int(eligible.sum()),
            "comparisons": int(d["n_peer"][eligible].sum()),
            "matched": int(np.rint(np.sum(d["n_peer"][eligible] * q[eligible]))),
        }
    return out


def main():
    out = {}
    for name in ("main", "test"):
        d = dataset(name)
        out[name] = {
            "matched": matched(d),
            "within_person": paired(d),
            "directed": raw_agreement(d),
        }
        print(name)
        for k, v in out[name]["matched"].items():
            q = v["same_reference"]
            print(
                k,
                v["log_time"]["items"],
                q["items"],
                q.get("difference", {}).get("mean"),
            )
    save("matched.json", out)


if __name__ == "__main__":
    main()
