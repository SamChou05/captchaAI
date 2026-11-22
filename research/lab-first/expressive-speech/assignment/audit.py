"""Bound listener agreement under unknown order of extra reviews."""

import json
from itertools import permutations

import numpy as np


def profile(h):
    n = (h >= 0).sum(1)
    pos = (h > 0).sum(1)
    absent = pos == 0
    present = pos == n
    split = ~(absent | present)
    two = n == 2
    out = {}
    for name, key in [
        ("all_absent", absent),
        ("mixed", split),
        ("all_present", present),
    ]:
        out[name] = [int((key & two).sum()), int((key & ~two).sum())]

    def rate(k):
        a, b = out[k]
        return float(b / (a + b)) if a + b else None

    out["min_absent_followup"] = rate("all_absent")
    out["min_present_followup"] = rate("all_present")
    out["max_split_followup"] = rate("mixed")
    return out


def panels(h):
    return np.array(["".join(str(i + 1) for i, v in enumerate(x) if v >= 0) for x in h])


def placement(d):
    h = d["human"]
    sets = panels(h)
    two = (h >= 0).sum(1) == 2
    # A common primary pair on a block must be a subset of every recorded panel.
    out = {"n": len(h), "n_two": int(two.sum())}
    for name, keys in [
        ("style", d["style"]),
        ("filename", d["filename"]),
        ("stem", d["stem"]),
        ("release_blocks_100", np.arange(len(h)) // 100),
    ]:
        groups = {}
        for i, key in enumerate(keys):
            groups.setdefault(key, []).append(i)
        used = [idx for idx in groups.values() if len(idx) > 1]
        impossible = sum(int(np.all(h[idx] >= 0, axis=0).sum() < 2) for idx in used)
        out[name] = {"repeated_groups": len(used), "no_possible_fixed_pair": impossible}
    out["by_panel"] = {key: profile(h[sets == key]) for key in sorted(set(sets))}
    out["by_duration"] = {
        k: profile(h[m])
        for k, m in [("le3", d["duration"] <= 3), ("gt3", d["duration"] > 3)]
    }
    style = [profile(h[d["style"] == s]) for s in np.unique(d["style"])]
    out["styles"] = len(style)
    out["styles_absent_lower_gt_discord_upper"] = sum(
        z["min_absent_followup"] > z["max_split_followup"] for z in style
    )
    out["overall"] = profile(h)
    return out


def possibilities(h, model):
    # Return possible human third-person agreement or agreement minus the model's.
    x = (h[h >= 0] > 0).astype(int)
    if len(x) == 2:
        if x[0] != x[1]:
            return [], False
        offset = 0 if model is None else int(x[0] == model)
        return [-offset, 1 - offset], False
    options = []
    dropped = False
    for a, b, c in permutations(x, 3):
        if a == b:
            options.append(int(a == c) - (0 if model is None else int(a == model)))
        else:
            dropped = True
    return options, dropped


def envelope(h, pred=None):
    # Assigning an initially discordant pair to a mixed 3/4-rated item removes
    # that item from the key pool. Extremize over all remaining admissible orders.
    mandatory = []
    optional = []
    rejected = 0
    for i, row in enumerate(h):
        scores, split = possibilities(row, pred[i] if pred is not None else None)
        if not scores:
            rejected += 1
        elif split:
            optional.append(scores)
        else:
            mandatory.append(scores)
    size = len(mandatory) + len(optional)

    def limits(fn, reverse):
        contributions = sorted([fn(x) for x in optional], reverse=reverse)
        original = sum(fn(x) for x in mandatory) + sum(contributions)
        return (original - np.cumsum([0] + contributions)) / (
            size - np.arange(len(optional) + 1)
        )

    lo = limits(min, True)
    hi = limits(max, False)
    return [
        {
            "supplemented_splits": j,
            "split_followup_rate": j / (j + rejected) if j + rejected else 0.0,
            "keys": size - j,
            "lower": float(low),
            "upper": float(high),
        }
        for j, (low, high) in enumerate(zip(lo, hi, strict=True))
    ]


def summarize(b, goals):
    record = {
        "outer": [min(i["lower"] for i in b), max(i["upper"] for i in b)],
        "min_followup_to_allow": {},
        "upper_bound_if_at_most": {},
    }
    for g in goals:
        record["min_followup_to_allow"][str(g)] = next(
            (i for i in b if i["upper"] >= g), None
        )
    for r in [0, 0.05, 0.1, 0.2, 0.3, 0.4]:
        row = max(
            [i for i in b if i["split_followup_rate"] <= r], key=lambda x: x["upper"]
        )
        record["upper_bound_if_at_most"][str(r)] = row["upper"]
    return record


def run(d):
    out = {"source": placement(d)}
    for t in ["2", "3"]:
        ix = d["index" + t]
        h = d["human"][ix]
        out[t] = {
            "cohort": profile(h),
            "pass": summarize(envelope(h), [0.8, 0.9, 0.919, 0.95]),
            "advantage": {
                k[2:]: summarize(envelope(h, v), [0, 0.05, 0.1, 0.149])
                for k, v in d.items()
                if k.startswith(t + "_")
            },
        }
    return out


if __name__ == "__main__":
    print(json.dumps(run(dict(np.load("evidence.npz"))), indent=2))
