"""Distinguish the 256 additional marginal votes from information in their links."""

import json
from pathlib import Path

import numpy as np

from episodes import test_events
from marginal import data
from panel import marginal
from prepare import subset
from summarize import acc, read, report


def main():
    d = data()
    old = {k: [] for k in (1, 3)}
    for f in range(10):
        hist, _, test, valid = subset(d, f, 10)
        path = Path(f"cache/without_{f}.npy")
        if path.exists():
            p = np.load(path)
        else:
            ker, _ = marginal(d, hist, np.array([], dtype=int), valid)
            p = ker.p
            np.save(path, p)
        for k in (1, 3):
            _, _, _, q = test_events(d, test, valid, k)
            old[k].extend(p[q])
    result = {}
    for k in [1, 3]:
        names, p, meta = read(k, 3)
        who, q, r, j, y, s, t, donor, flipped, other = meta.T
        q = q.astype(int)
        r = r.astype(int)
        user = who.astype(int)
        denom = np.bincount(user)[user]
        wt = 1 / denom
        wt = wt / wt.sum()
        measurements = {}
        base = p[:, :, names.index("population")]
        own = np.broadcast_to(np.array(old[k])[None, :], base.shape)
        methods = {"original": own, "population": base}
        for m in ["historical_1", "linked128_1", "synthetic_1", "synthetic_full_1"]:
            v = methods[m] = p[:, :, names.index(m)]
            change = (v > 0.5) != (base > 0.5)
            success = acc(v, y)
            out = np.mean(np.sum(change * wt, axis=1))
            wins = np.mean(np.sum(change * wt * success, axis=1))
            measurements[m] = {"fraction_switched": out, "win_given_switch": wins / out}
        a = np.vstack([acc(z, y).mean(0) for z in methods.values()]).T
        b = np.vstack([((z - y) ** 2).mean(0) for z in methods.values()]).T
        c = [
            ("population", "original"),
            ("linked128_1", "population"),
            ("historical_1", "population"),
            ("synthetic_1", "population"),
        ]
        groups = {}
        for name, keep in [
            ("all", np.ones(len(user), bool)),
            ("fast", d["gap"][user, 0] <= 5),
            ("slow", d["gap"][user, 0] > 5),
        ]:
            groups[name] = report(
                a[keep],
                b[keep],
                who[keep],
                d["g"][q][keep],
                d["g"][r][keep],
                list(methods),
                c,
            )
        result[str(k)] = dict(methods=groups, switch=measurements)
    Path("results/aggregate.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
