"""Post-hoc query selection under a fixed one-vote budget per screen."""

import json
import sys
from collections import defaultdict

import numpy as np

from evaluate import ROOT, VOTE, Clusters, hash_id, mismatch, predict, take, weight
from transfer import STACK, data


def value(interest, other, w):
    after = (1 - w) * interest + w * VOTE
    return np.array([1 - interest, interest]) @ np.maximum(after, other) - max(
        interest, other
    )


def observations(d, p, w, category):
    c = d["c"]
    prior = mismatch(c, p)
    count = np.where(c, 5 - d["n"], d["n"])
    groups = defaultdict(list)
    for i in range(len(p)):
        if category == "either" or c[i] == (category == "clickable"):
            groups[d["img_id"][i]].append(i)
    rows = []
    for screen, indices in groups.items():
        if len(indices) < 2:
            continue
        i, j = sorted(indices, key=lambda idx: (-prior[idx], hash_id(d["keys"][idx])))[
            :2
        ]
        leader = value(prior[i], prior[j], w)
        alt = value(prior[j], prior[i], w)
        picked = max(leader, alt) > 1e-12
        a, b = (j, i) if alt > leader else (i, j)
        risk = (1 - w) * prior[a] + w * VOTE
        keep = risk >= prior[b] if a == i else risk > prior[b]
        prob = np.array([1 - count[a] / 5, count[a] / 5])
        new = prob @ np.where(keep, (count[a] - VOTE) / 4, count[b] / 5)
        old = count[i] / 5
        if not picked:
            assert np.isclose(old, new)
        rows.append(
            {
                "img_id": screen,
                "app": d["app"][i],
                "before": old,
                "after": new,
                "picked": bool(picked),
                "asked": d["keys"][a] if picked else "",
                "runner": bool(a == j and picked),
                "flips": float(prob @ np.where(keep, a == j, b == j)),
            }
        )
    return rows


def stats(rows):
    c = Clusters([r["app"] for r in rows])
    return {
        "screens": len(rows),
        "apps": c.n,
        "asked": sum(r["picked"] for r in rows),
        "asked_runner": sum(r["runner"] for r in rows),
        **{k: np.mean([r[k] for r in rows]) for k in ["before", "after", "flips"]},
        "delta": c.interval(np.array([r["after"] - r["before"] for r in rows])),
    }


def run():
    d = data()
    cal = d["split"] == "eval"
    p = predict(d, STACK, cal)
    w = weight(d, p, cal, "human")
    out = {}
    for kind in ["clickable", "static", "either"]:
        rows = observations(take(d, ~cal), p[~cal], w, kind)
        out[kind] = {
            "all": stats(rows),
            "asked_only": stats([r for r in rows if r["picked"]]),
        }
    return out


if __name__ == "__main__":
    r = run()
    f = ROOT / "active.json"
    if "--check" in sys.argv:
        assert r == json.loads(f.read_text())
    else:
        f.write_text(json.dumps(r, indent=2) + "\n")
    print(r)
