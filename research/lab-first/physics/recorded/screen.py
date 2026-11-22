"""Estimate fresh archived vote success after unanimous prescreening of an item."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph import load


def clusters(prompts):
    values, group = np.unique(prompts, return_inverse=True)
    n = len(values)
    draw = np.random.default_rng(209).multinomial(n, np.full(n, 1 / n), size=4000)
    return group, draw


def rate(num, denom, groups):
    group, draw = groups
    a = draw @ np.bincount(group, weights=num)
    b = draw @ np.bincount(group, weights=denom)
    ix = b > 0
    if not ix.any():
        return None
    ci = np.percentile(a[ix] / b[ix], [2.5, 97.5])
    return [float(np.sum(num) / np.sum(denom)), *ci.tolist()]


def passes(y, n, k):
    if y < k:
        return 0
    return math.comb(y, k) / math.comb(n, k)


def screen(records):
    out = {}
    for k in (0, 1, 2, 3, 4, 9):
        # Ex-ante draw a scene uniformly, then an eligible comparison within it.
        items = [r for r in records if r["n"] > k]
        if not items:
            continue
        groups = clusters([r["prompt"] for r in items])
        counts = Counter(r["real"] for r in items)
        weight = np.array([1 / counts[r["real"]] for r in items])
        survive = np.array([passes(r["positive"], r["n"], k) for r in items])
        agree = np.array([passes(r["positive"], r["n"], k + 1) for r in items])
        row = {
            "n": len(items),
            "scenes": len(counts),
            "coverage": rate(weight * survive, weight, groups),
            "human": rate(weight * agree, weight * survive, groups),
        }
        if k == 0:
            row["all_votes"] = sum(r["n"] for r in items)
            row["correct_votes"] = sum(r["positive"] for r in items)
        for name in items[0].get("models", {}):
            pick = np.array([r["models"][name] for r in items])
            row[name] = rate(weight * survive * pick, weight * survive, groups)
            row["human_minus_" + name] = rate(
                weight * (agree - survive * pick), weight * survive, groups
            )
        out[k] = row
    return out


def original(c, footage, edges):
    records = {
        i: [] for i in ("blind", "reference", "blind_shared", "reference_shared")
    }
    matched = []
    for real in sorted(footage):
        p = c["meta"][real][0]
        for uid, (a, b, d, e) in edges[real].items():
            shared = (a + b) * (d + e) > 0
            for key, pos, total in [("blind", a, a + b), ("reference", d, d + e)]:
                if total:
                    row = {
                        "real": real,
                        "prompt": p,
                        "candidate": uid,
                        "positive": pos,
                        "n": total,
                    }
                    records[key].append(row)
                    if shared:
                        records[key + "_shared"].append(row)
            if shared:
                matched.append((real, p, d / (d + e) - a / (a + b)))
    out = {k: screen(v) for k, v in records.items()}
    counts = Counter(real for real, _, _ in matched)
    w = np.array([1 / counts[real] for real, _, _ in matched])
    gains = np.array([x for _, _, x in matched])
    out["matched_ref_minus_blind"] = rate(
        w * gains, w, clusters([p for _, p, _ in matched])
    )
    return out


if __name__ == "__main__":
    print(json.dumps(original(*load()), indent=2))
