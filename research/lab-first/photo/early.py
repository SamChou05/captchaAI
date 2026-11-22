"""Compare first to subsequent votes in a common four-photo cohort."""

import json
from pathlib import Path

import numpy as np

from link import Kernel, fit, predict
from marginal import data
from prepare import subset
from summarize import acc, report


def build(d, ker, hist, tr, supplier, cached):
    pair = d["pair"][hist, :4]
    votes = d["label"][hist, :4]
    i, j = np.triu_indices(4, 1)
    mask = (pair >= 0) & tr[pair] & (votes >= 0)
    ok = mask[:, i] & mask[:, j] & (d["g"][pair[:, i]] != d["g"][pair[:, j]])
    a, b = pair[:, i][ok], pair[:, j][ok]
    x = ker.features(a, b)
    y = ker.targets(a, b, votes[:, i][ok], votes[:, j][ok])
    sa, sb = d["pair"][supplier, :2].T
    xs = ker.features(sa, sb)
    ys = ker.targets(sa, sb, *d["label"][supplier, :2].T)
    models = dict(zip(cached["coef_names"].tolist(), cached["beta"]))
    models["first4history"] = fit(x, y)
    models["first4added"] = fit(np.vstack([x, xs]), np.r_[y, ys])
    return models


def main():
    d = data()
    methods = [
        "linked128",
        "historical",
        "synthetic",
        "synthetic_full",
        "shuffled128",
        "synthetic128",
        "first4history",
        "first4added",
    ]
    outs = {}
    for pos in (1, 2, 3, "all"):
        k = 1 if pos == "all" else pos
        names = ["population"]
        comps = []
        for j in range(1, k + 1):
            suffix = "_" + str(j)
            names.extend(m + suffix for m in methods)
            comps.extend(
                (m + suffix, "population")
                for m in ("linked128", "first4history", "synthetic")
            )
            comps.extend(
                ("linked128" + suffix, m + suffix)
                for m in (
                    "first4history",
                    "synthetic",
                    "synthetic_full",
                    "shuffled128",
                    "synthetic128",
                )
            )
            comps.append(("first4added" + suffix, "first4history" + suffix))
            if j > 1:
                comps.append(("linked128" + suffix, "linked128_1"))
        blocks = []
        for fold in range(10):
            hist, _, test, tr = subset(d, fold, 10)
            ids = d["pair"][test, :4]
            ok = ((ids >= 0) & (d["label"][test, :4] >= 0)).all(1)
            ok &= (np.diff(np.sort(d["g"][ids], axis=1), axis=1) > 0).all(1)
            u = test[ok]
            if pos == "all":
                q = d["pair"][u, 1:4].ravel()
                ans = d["label"][u, 1:4].ravel()
                u = np.repeat(u, 3)
            else:
                q = d["pair"][u, pos]
                ans = d["label"][u, pos]
            refs = d["pair"][u, :k]
            assert not tr[refs].any() and not tr[q].any()
            prob = []
            for rep in range(3):
                m = np.load(f"cache/marginal_{fold}_{rep}.npz")
                p = m["prior"]
                ker = Kernel(d, p, tr, m["n"])
                old = np.load(f"cache/episode_{fold}_{rep}.npz")
                models = build(d, ker, hist, tr, m["suppliers"], old)
                values = predict(ker, models, refs, d["label"][u, :k], q, p)
                prob.append(np.column_stack([values[n] for n in names]))
            est = np.stack(prob)
            blocks.append(
                (
                    acc(est, ans[:, None]).mean(0),
                    ((est - ans[:, None]) ** 2).mean(0),
                    u,
                    d["g"][q],
                    d["g"][refs[:, 0]],
                )
            )
        inputs = [np.concatenate([b[i] for b in blocks]) for i in range(5)]
        scope = "first_to_next_three" if pos == "all" else "trial" + str(pos + 1)
        outs[scope] = report(*inputs, names, comps)
    Path("results/early.json").write_text(json.dumps(outs, indent=2) + "\n")


if __name__ == "__main__":
    main()
