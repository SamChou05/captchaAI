import json

import numpy as np

from marginal import data
from prepare import read


def source():
    d = data()
    m = json.load(open("cache/aliases.json"))
    ids = np.load("cache/descriptors.npz")["ids"]
    lookup = {
        (ids[a].split("_")[0], int(lo), int(hi)): i
        for i, (a, b, g, c, letter, lo, hi) in enumerate(d["table"])
    }
    people = read()
    fixed = []
    test = []
    scenes = set()
    d["device"] = np.array([v[2] for v in people])
    for n, (rs, _, _) in enumerate(people):
        if not rs[0]["scene_id"].startswith("F"):
            continue
        fixed.append(n)
        if rs[0]["user_id"] not in m["donors"]:
            test.append(n)
        for j, r in enumerate(rs[:16]):
            scene, lo, hi = m["mapping"][r["scene_id"]]
            assert lo < hi
            p = lookup[scene, lo, hi]
            d["pair"][n, j] = p
            scenes.add(d["g"][p])
        assert len(set(d["g"][d["pair"][n, :16]])) == 16
    valid = ~np.isin(d["g"], list(scenes))
    nonpanel = np.setdiff1d(np.arange(len(people)), fixed)
    assert nonpanel.size + len(fixed) == 739
    return d, np.array(test), nonpanel, valid


def targeted(d, suppliers, valid, collections=(13, 31, 32, 41)):
    pairs = []
    for uid in suppliers:
        x = d["pair"][uid]
        style = d["style"][x]
        g = d["g"][x]
        ok = (
            (d["label"][uid] >= 0)
            & (x >= 0)
            & valid[x]
            & np.isin(d["c"][x], collections)
        )
        a, b = np.where(
            np.triu(
                (style[:, None] == style[None, :])
                & (g[:, None] != g[None, :])
                & ok[:, None]
                & ok[None, :],
                1,
            )
        )
        if len(a):
            first = np.lexsort((a, b))[0]
            pairs.append([uid, a[first], b[first]])
    return np.array(pairs)


if __name__ == "__main__":
    d, t, users, valid = source()
    print(
        "test", len(t), "other", len(users), "holdout groups", len(set(d["g"][~valid]))
    )
    print(
        "targeted", len(targeted(d, users[::2], valid)), len(targeted(d, users, valid))
    )
