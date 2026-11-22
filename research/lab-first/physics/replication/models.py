"""Compare historical-only model selection and nonnegative score stacking."""

import numpy as np
from design import AUTOS, columns, delta, diff, families, fixed, partitions, sample
from scipy.optimize import nnls


def features(cols, method):
    models = AUTOS[:-1]  # Two separate Codex readers, including each just once.
    if method == "stack":
        return np.stack([diff(cols[k]) for k in models], 1)
    return np.column_stack([delta(cols[k]) for k in models])


def fit(X, y, w, V, group, testgroups, method, symmetric=False):
    x = X.copy()
    vals = V.copy()
    ys = y.copy()
    intercept = np.zeros(len(V))
    if not symmetric:
        for g in set(group):
            ix = group == g
            te = testgroups == g
            xm = np.average(X[ix], weights=w[ix], axis=0)
            ym = np.average(y[ix], weights=w[ix])
            x[ix] -= xm
            ys[ix] -= ym
            vals[te] -= xm
            intercept[te] = ym
    scale = np.maximum(1e-9, np.sqrt(np.average(x * x, weights=w, axis=0)))
    x = x / scale
    design = x * np.sqrt(w)[:, None]
    target = ys * np.sqrt(w)
    d = x.shape[1]
    if method == "stack":
        coef = nnls(
            np.vstack([design, np.eye(d) * np.sqrt(10)]), np.r_[target, np.zeros(d)]
        )[0]
    else:
        coef = np.linalg.solve(design.T @ design + 10 * np.eye(d), design.T @ target)
    return (vals / scale) @ coef + intercept


def learn(rows, discovery, obs):
    here = columns(rows)
    old = columns(discovery)
    out = fixed(here)
    gen = families(rows)
    prev = families(discovery)
    diagnostics = []
    distributions = []

    def add(tag, idx, pred, single):
        dst = out if single else after
        if tag not in dst:
            dst[tag] = np.full(len(gen) if single else len(obs.ids), np.nan)
        dst[tag][idx] = pred

    after = {}
    choices = list(out)
    for fi, (test, allowed, blocked) in enumerate(partitions(rows, discovery)):
        # Historical training never uses a person from a tested pair.
        prior = sample(rows, ~test, blocked, "evalonly")
        fitdata = sample(rows, ~test, blocked)
        previous = sample(discovery, allowed, blocked)
        assert all(
            not set(v.users.ravel()) & set(map(int, blocked))
            for v in [prior, fitdata, previous]
        )
        best = max(
            choices,
            key=lambda k: np.average(
                np.sign(out[k][prior.ids]) * np.sign(prior.margin), weights=prior.weight
            ),
        )
        add("selected", test, out[best][test], True)
        diagnostics.append(
            dict(
                fold=fi,
                test_pairs=int(test.sum()),
                test_users=len(blocked),
                train_all=len(set(prior.ids)),
                train_strict=len(set(fitdata.ids)),
                train_discovery=len(set(previous.ids)),
                selected=best,
            )
        )
        freq = {}
        for g in np.unique(gen[test]):
            table = {}
            ids = gen[fitdata.ids] == g
            for vals, w in zip(fitdata.source[ids, :, 0], fitdata.weight[ids]):
                k = tuple(vals)
                table[k] = table.get(k, 0.0) + w
            assert table
            denom = sum(table.values())
            freq[g] = {k: v / denom for k, v in table.items()}
        distributions.append((test, freq))
        selected = test[obs.ids]
        for method in ("stack", "ridge"):
            x = features(here, method)
            Y = prior
            base = fit(
                x[Y.ids], Y.margin, Y.weight, x[test], gen[Y.ids], gen[test], method
            )
            add(method + "_all", test, base, True)
            for domain, source, train, xtrain, c in [
                ("matched", here, fitdata, gen, False),
                ("discovery", old, previous, prev, True),
            ]:
                if domain == "discovery" and method != "stack":
                    continue
                name = method + "_" + domain
                assert len(set(train.ids)) >= 5
                feat = features(source, method)[train.ids]
                g = xtrain[train.ids]
                base = fit(
                    feat, train.margin, train.weight, x[test], g, gen[test], method, c
                )
                add(name, test, base, True)
                aug = fit(
                    np.c_[feat, train.timing],
                    train.margin,
                    train.weight,
                    np.c_[x[obs.ids[selected]], obs.timing[selected]],
                    g,
                    gen[obs.ids[selected]],
                    method,
                    c,
                )
                add(name + "_human", selected, aug, False)
    assert all(np.isfinite(v).all() for v in out.values())
    return out, after, diagnostics, distributions
