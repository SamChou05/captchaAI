"""Timing, human-to-human agreement, and their joint first-visit yield."""

from collections import Counter

import numpy as np

from data import BUDGETS, dataset, mean_estimate, save


def stages(d):
    std = d["standard"]
    p = d["position"]
    ix = d["index"]
    b = d["block"]
    t = d["trial"]
    return {
        "all_rows": np.ones(len(p), bool),
        "standard": std,
        "catch": d["types"] == 2,
        "first_recorded": ix == 0,
        "first_slot_standard": (ix == 0) & std,
        "first_slot_catch": (ix == 0) & ~std,
        "first_standard": std & (p == 1),
        "2-5": std & (p >= 2) & (p <= 5),
        "6-20": std & (p >= 6) & (p <= 20),
        "21-200": std & (p > 20) & (p <= 200),
        "201+": std & (p > 200),
        "later_set_zero": std & (b > 1) & (t == 0),
        "later_set_rest": std & (b > 1) & (t > 0),
    }


def panel(d, mask):
    sec = d["sec"][mask]
    if not len(sec):
        return {"n": 0}
    result = {
        "n": len(sec),
        "people": len(np.unique(d["who"][mask])),
        "quantiles": np.quantile(sec, [0, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
        "under_3": int((sec < 3).sum()),
        "timely": {str(t): int((sec <= t).sum()) for t in BUDGETS},
    }
    for name in ("peer", "consensus"):
        p = d[name]
        valid = mask & np.isfinite(p)
        n = int(valid.sum())
        result[name] = {"n": n}
        if not n:
            continue
        result[name].update(
            hits=float(p[valid].sum()),
            agreement=mean_estimate(p[valid], d["first_item"][valid]),
        )
    return result


def wilson(h, n):
    p = h / n
    z = 1.96
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    rad = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return [max(0.0, mid - rad), mid + rad]


def first(d, mask):
    sec = d["sec"][mask]
    gen = np.random.default_rng(5402)
    median = np.median(gen.choice(sec, size=(5000, len(sec))), axis=1)
    out = {"median_ci95": np.quantile(median, [0.025, 0.975]).tolist()}
    for t in BUDGETS:
        deadline = d["sec"] <= t
        ok = mask & deadline
        row = {
            "n": int(mask.sum()),
            "timely": int(ok.sum()),
            "timely_wilson": wilson(ok.sum(), mask.sum()),
        }
        for k in ("peer", "consensus"):
            r = d[k]
            avail = mask & np.isfinite(r)
            within = avail & deadline
            unit = d["first_item"]
            credit = float(r[within].sum())
            row[k] = {
                "assessable": int(avail.sum()),
                "timely_assessable": int(within.sum()),
                "hits": credit,
                "joint_assessable": mean_estimate(
                    deadline[avail] * r[avail], unit[avail]
                ),
                "agreement_if_timely": mean_estimate(r[within], unit[within]),
                "all_first_bounds": [
                    credit / mask.sum(),
                    (credit + np.sum(ok & ~avail)) / mask.sum(),
                ],
            }
        out[str(t)] = row
    return out


def audit(d):
    u = d["who"]
    first = d["index"] == 0
    std = d["standard"]
    n = np.bincount(u[std])
    raw = d["raw"]
    c = d["types"] == 2
    good = (raw[:, 3:6] == d["choice"][:, None]).sum(1) == 1
    first_std = std & (d["position"] == 1)
    info = {
        "participants": len(n),
        "rows": len(u),
        "standard": int(std.sum()),
        "first_not_trial_zero": int((first & (d["trial"] != 0)).sum()),
        "catch": int(c.sum()),
        "catch_right": int((c & good).sum()),
        "three_same": int((d["types"] == 1).sum()),
        "same_item_seen_before": int(d["dupes"].sum()),
        "n_standard_by_person": {str(k): int(v) for k, v in Counter(n).items()},
        "first_npeers": {
            str(k): int(v) for k, v in Counter(d["n_peer"][first_std]).items()
        },
    }
    related = [v for v in d["groups"].values() if len(v) > 1]
    info["same_first_item_groups"] = sum(
        len(set(d["first_item"][v])) == 1 for v in related
    )
    info["same_position_groups"] = sum(len(set(d["position"][v])) == 1 for v in related)
    info["matched_item_groups"] = len(related)
    info["complete_220_first"] = panel(d, first_std & (n[u] == 220))
    return info


def latency(d):
    mask = d["standard"]
    p = d["position"]
    out = {}
    for label, select in [
        ("all", mask),
        ("first", mask & (p == 1)),
        ("2-20", mask & (p > 1) & (p <= 20)),
        ("later", mask & (p > 20)),
    ]:
        stats = {}
        for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 1e8)]:
            ok = select & (d["sec"] > lo) & (d["sec"] <= hi)
            row = panel(d, ok)
            stats[str(lo)] = {
                k: v for k, v in row.items() if k in ("n", "peer", "consensus")
            }
        out[label] = stats
    return out


def run(name):
    d = dataset(name)
    s = stages(d)
    firsts = {k: first(d, s[k]) for k in ["first_standard", "first_slot_standard"]}
    totals = d["sec"].copy()
    for j in np.flatnonzero(s["first_standard"]):
        earlier = (d["who"] == d["who"][j]) & (d["index"] < d["index"][j])
        totals[j] += d["sec"][earlier].sum()
    until_first = panel({**d, "sec": totals}, s["first_standard"])
    return {
        "until_first": until_first,
        "audit": audit(d),
        "stage": {k: panel(d, mask) for k, mask in s.items()},
        "first": firsts,
        "by_time": latency(d),
    }


if __name__ == "__main__":
    result = {name: run(name) for name in ["main", "test"]}
    save("summary.json", result)
    for key in result:
        s = result[key]["stage"]["first_standard"]
        print(key, s)
