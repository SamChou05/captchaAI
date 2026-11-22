"""Stronger historical users, temporal matching, and retrospective probe selection."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from episodes import test_events
from link import Kernel, fit, functions, learn, predict
from marginal import data
from prepare import read, subset
from summarize import acc, report


def corr(d, kernel, users, train, num):
    a = d["pair"][users, :num]
    y = d["label"][users, :num]
    valid = (a >= 0) & (y >= 0) & train[a]
    ok = valid[:, 1:] & valid[:, :-1] & (d["g"][a[:, 1:]] != d["g"][a[:, :-1]])
    i, j = a[:, :-1][ok], a[:, 1:][ok]
    return kernel.features(i, j), kernel.targets(i, j, y[:, :-1][ok], y[:, 1:][ok])


def emulated(d, kernel, users, valid):
    # Empirical Bayes: each historical user has a partially pooled taste vector
    # in a style basis. Turn these into synthetic users with exact target marginals.
    p = kernel.p
    lo = d["family"] * 10 + d["lo"]
    hi = d["family"] * 10 + d["hi"]
    groups = np.unique(np.r_[lo, hi])
    style = (hi[:, None] == groups).astype(float) - (lo[:, None] == groups)
    features = np.column_stack(
        [kernel.preferences * 0.48, style * 0.62, d["dx"][:, :8], p - 0.5]
    )
    coef = []
    for u in users:
        ids = d["pair"][u]
        y = d["label"][u]
        keep = (ids >= 0) & (y >= 0) & valid[ids]
        if not np.any(keep):
            continue
        x = features[ids[keep]]
        z = (y[keep] - p[ids[keep]]) / kernel.std[ids[keep]]
        coef.append(np.linalg.solve(x.T @ x + 4 * np.eye(x.shape[-1]), x.T @ z))
    dev = features @ np.stack(coef).T
    dev -= dev.mean(axis=1, keepdims=True)
    pred = logit(p[:, None]) + 2 * dev
    for j in range(4):
        r = expit(pred)
        pred += (p[:, None] - r.mean(1, keepdims=True)) / (r * (1 - r)).mean(
            1, keepdims=True
        )
    out = expit(pred)
    assert abs(out.mean(1) - p).max() < 1e-5
    return out


def posterior(users, s, y, q, k):
    point = users[s[:, :k]]
    w = np.prod(np.where(y[:, :k, None], point, 1 - point), axis=1)
    return (w * users[q]).sum(1) / w.sum(1)


def donor_records(d):
    by = defaultdict(dict)
    for u, (ids, y) in enumerate(zip(d["pair"], d["label"])):
        for j, (pair, answer) in enumerate(zip(ids, y)):
            if answer >= 0 and pair >= 0:
                by[(pair, d["device"][u], d["hi_left"][u, j])].setdefault(u, answer)
    probs = []
    for u in range(len(d["pair"])):
        key = (d["pair"][u, 0], d["device"][u], d["hi_left"][u, 0])
        vals = [v for a, v in by[key].items() if a != u]
        probs.append(np.mean(vals) if vals else np.nan)
    return np.array(probs)


def make():
    d = data()
    d["device"] = np.array([v[2] for v in read()])
    other = donor_records(d)
    results = {k: [] for k in (1, 3)}
    for f in range(10):
        hist, supp, test, valid = subset(d, f, 10)
        temp = {k: [] for k in (1, 3)}
        for rep in range(3):
            m = np.load(f"cache/marginal_{f}_{rep}.npz")
            sup = m["suppliers"]
            p = m["prior"]
            ker = Kernel(d, p, valid, m["n"])
            xs, ys = corr(d, ker, sup, valid, 2)
            xh, yh = corr(d, ker, hist, valid, 2)
            assert len(ys) == 128
            models, _ = learn(ker, hist, sup, valid)
            models.update(
                hist_first=fit(xh, yh),
                adjacent=fit(*corr(d, ker, hist, valid, 80)),
                pooled_first=fit(np.vstack((xh, xs)), np.r_[yh, ys]),
            )
            small = np.zeros(len(models["historical"]))
            ix = [2, 3, 4]
            small[ix] = fit(xs[:, ix], ys)
            models["small128"] = small
            group = emulated(d, ker, hist, valid)
            sa = d["pair"][sup, :1]
            sy = d["label"][sup, :1]
            sq = d["pair"][sup, 1]
            z = d["label"][sup, 1]
            gain = posterior(group, sa, sy, sq, 1) - p[sq]
            scale = np.clip(
                (np.sum(gain * (z - p[sq])) + 0.2) / (np.sum(gain**2) + 0.2), 0, 4
            )
            for k in (1, 3):
                u, j, ref, q = test_events(d, test, valid, k)
                y = d["label"][u, :k]
                target = d["label"][u, j]
                options = predict(ker, models, ref, y, q, p)
                show = {"population": p[q]}
                if k == 3:
                    keys, components = functions(
                        ker, models, ref.ravel(), np.repeat(q, 3)
                    )
                    for arm in ("historical", "linked128", "synthetic"):
                        rho = components[:, keys.index(arm)].reshape(len(q), 3)
                        # Choose a single probe globally for each user, using
                        # anticipated query features but no preference labels.
                        info = np.zeros((len(d["pair"]), 3))
                        np.add.at(info, u, rho**2)
                        index = info.argmax(1)[u]
                        ix = np.arange(len(q))
                        z = ref[ix, index]
                        offset = (y[ix, index] - p[z]) / ker.std[z]
                        show["active_" + arm] = np.clip(
                            p[q] + ker.std[q] * rho[ix, index] * offset, 0, 1
                        )
                for n in range(1, k + 1):
                    updated = posterior(group, ref, y, q, n)
                    show["empirical_" + str(n)] = updated
                    show["empirical_plus128_" + str(n)] = np.clip(
                        p[q] + scale * (updated - p[q]), 0, 1
                    )
                    for arm in [
                        "historical",
                        "linked128",
                        "synthetic",
                        "synthetic_full",
                        "hist_first",
                        "adjacent",
                        "pooled_first",
                        "small128",
                    ]:
                        key = arm + "_" + str(n)
                        show[key] = options[key]
                names = list(show)
                array = np.column_stack(list(show.values()))
                a = acc(array, target[:, None])
                b = (array - target[:, None]) ** 2
                for name in ["historical", "linked128"]:
                    pr = other[u]
                    zero = options["donor_" + name + "_0"]
                    one = options["donor_" + name + "_1"]
                    a = np.column_stack(
                        [a, acc(zero, target) * (1 - pr) + pr * acc(one, target)]
                    )
                    b = np.column_stack(
                        [b, (zero - target) ** 2 * (1 - pr) + pr * (one - target) ** 2]
                    )
                    names.append("donor_" + name)
                temp[k].append((a, b, u, d["g"][q], d["g"][ref[:, 0]], names))
        for k, v in temp.items():
            results[k].append(
                (
                    np.mean([s[0] for s in v], axis=0),
                    np.mean([s[1] for s in v], axis=0),
                    *v[0][2:],
                )
            )
        print(f, flush=True)
    return results


def main():
    results = {}
    for k, v in make().items():
        a, b, u, g, s = [np.concatenate([z[i] for z in v]) for i in range(5)]
        names = v[0][5]
        idx = len(names) - 2
        labels = names[:idx]
        pairs = [(a, "population") for a in labels if a != "population"]
        for n in range(1, k + 1):
            suf = "_" + str(n)
            for x, y in [
                ("pooled_first", "hist_first"),
                ("linked128", "hist_first"),
                ("empirical_plus128", "empirical"),
                ("small128", "synthetic"),
                ("linked128", "empirical"),
            ]:
                pairs.append((x + suf, y + suf))
        if k == 3:
            for x in ["historical", "linked128", "synthetic"]:
                pairs.append(("active_" + x, x + "_1"))
        out = report(a[:, :idx], b[:, :idx], u, g, s, labels, pairs)
        ok = np.isfinite(a[:, -1])
        out["donor"] = report(
            a[ok],
            b[ok],
            u[ok],
            g[ok],
            s[ok],
            names,
            [("historical_1", "donor_historical"), ("linked128_1", "donor_linked128")],
        )
        results[str(k)] = out
    Path("results/robust.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
