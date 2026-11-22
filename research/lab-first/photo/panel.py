"""Test the recovered fixed panels with entirely separate training people and photos."""

import json
from pathlib import Path

import numpy as np

from link import Kernel, learn, predict
from marginal import population_model
from panel_data import source, targeted
from summarize import acc, endpoints, report


def marginal(d, history, suppliers, valid):
    n, yes, pred, weights = population_model(d, history, suppliers, valid)
    p = pred @ weights
    prior = (yes + 8 * p) / (n + 8)
    return Kernel(d, p, valid, n), prior.clip(0.02, 0.98)


def get_suppliers(d, pool, valid, scheme, rep):
    if scheme == "targeted":
        sel = targeted(d, pool, valid)
    else:
        s = d["pair"][pool, :2]
        ok = np.all((s >= 0) & (d["label"][pool, :2] >= 0) & valid[s], axis=1)
        ok &= d["g"][s[:, 0]] != d["g"][s[:, 1]]
        sel = np.array([[u, 0, 1] for u in pool[ok]])
    ix = np.random.default_rng(169 + 8 * rep).choice(len(sel), 128, replace=False)
    copy = d.copy()
    for name in ["pair", "label"]:
        arr = copy[name] = d[name].copy()
        for u, a, b in sel[ix]:
            arr[u, :2] = arr[u, [a, b]]
    return copy, sel[ix]


def events(d, test, k):
    pairs = d["pair"][:, :16]
    y = d["label"][:, :16]
    indices = []
    for u in test:
        ids = pairs[u]
        yes = np.flatnonzero(y[u] >= 0)
        if k == "same":
            for a, i in enumerate(yes):
                for j in yes[a + 1 :]:
                    if (
                        d["letter"][ids[i]] == 3
                        and d["style"][ids[i]] == d["style"][ids[j]]
                    ):
                        indices.append([u, j, i])
        else:
            size = {"next": 1, "later": 3}[k]
            if (y[u, :size] < 0).any():
                continue
            for j in yes:
                if j >= size and (k != "next" or j == 1):
                    indices.append([u, j, *range(size)])
    z = np.array(indices)
    user, j = z[:, :2].T
    times = z[:, 2:]
    supports = pairs[user[:, None], times]
    query = pairs[user, j]
    first = times[:, 0]
    sep = y[user[:, None], times]
    donor = np.full(len(user), np.nan)
    left = d["hi_left"][:, :16]
    for idx, (u, t) in enumerate(zip(user, first)):
        candidates = test[(test != u) & (d["device"][test] == d["device"][u])]
        same = (
            (pairs[candidates] == pairs[u, t])
            & (y[candidates] >= 0)
            & (left[candidates] == left[u, t])
        )
        if np.any(same):
            donor[idx] = np.mean(y[candidates][same])
    return user, query, y[user, j], supports, sep, donor


def panel(d, indices, historic, supplier, valid, exact, kernel, models, scope):
    u, q, t, s, y, donor = indices
    assert not valid[q].any() and not valid[s].any()
    m = predict(kernel, models, s, y, q, exact)
    if scope == "same":
        m["copy"] = y[:, 0]
        assert (d["style"][q] == d["style"][s[:, 0]]).all()
    names = [v for v in m if not v.startswith("donor")]
    a = np.stack([acc(m[z], t) for z in names], axis=1)
    b = np.stack([(m[z] - t) ** 2 for z in names], axis=1)
    for name in ["historical", "linked128", "synthetic"]:
        p0 = m["donor_" + name + "_0"]
        p1 = m["donor_" + name + "_1"]
        e0 = 1 - donor
        e1 = donor
        a = np.column_stack([a, e0 * acc(p0, t) + e1 * acc(p1, t)])
        b = np.column_stack([b, e0 * (p0 - t) ** 2 + e1 * (p1 - t) ** 2])
        names.append("donor_" + name)
    return names, a, b


def run():
    orig, test, non, valid = source()
    history = non[1::2]
    pool = non[::2]
    tasks = {k: events(orig, test, k) for k in ["next", "later", "same"]}
    result = {}
    for scheme in ("ordinary", "targeted"):
        data = {k: [] for k in tasks}
        designs = []
        for rep in range(5):
            d, which = get_suppliers(orig, pool, valid, scheme, rep)
            suppliers = which[:, 0]
            kernel, exact = marginal(d, history, suppliers, valid)
            models, _ = learn(kernel, history, suppliers, valid)
            for k, ev in tasks.items():
                data[k].append(
                    panel(orig, ev, history, suppliers, valid, exact, kernel, models, k)
                )
            designs.append(
                np.quantile(which[:, 1:] + 1, [0.25, 0.5, 0.75], axis=0).tolist()
            )
            print(scheme, rep, flush=True)
        scores = {}
        for scope, values in data.items():
            u, q, t, ss, y, donor = tasks[scope]
            s = ss[:, 0]
            g = d["g"][q]
            r = d["g"][s]
            names = values[0][0]
            a = np.mean([x[1] for x in values], axis=0)
            b = np.mean([x[2] for x in values], axis=0)
            both = ss.shape[1]
            comp = endpoints(both)
            if scope == "same":
                comp.append(("copy", "population"))
            keep = [v for v in names if not v.startswith("donor")]
            out = report(a[:, : len(keep)], b[:, : len(keep)], u, g, r, keep, comp)
            donors = np.isfinite(donor)
            out["donor"] = report(
                a[donors],
                b[donors],
                u[donors],
                g[donors],
                r[donors],
                names,
                [
                    (m + "_1", "donor_" + m)
                    for m in ["linked128", "historical", "synthetic"]
                ],
            )
            scores[scope] = out
        result[scheme] = dict(tasks=scores, reference_order_quantiles=designs)
        Path("results/panels.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
