"""Order-free identification bounds for the first two judges.

For the symmetric version either member of the initial pair is equally likely
to be the verification key. Also give worst-case chronological-key bounds.
"""

import itertools, json
import numpy as np
from evaluate import freq, signals, get_kernels, partition
from study import fit


def cases(maxsec):
    d = dict(np.load("short.npz"))
    keep = d["duration"] <= maxsec
    return {
        k: v if k.startswith("long_") or k == "donor" else v[keep] for k, v in d.items()
    }


def predict(d):
    p = signals(d)
    K = get_kernels(d, p)["joint"]
    labels = freq(d["human"])
    fold = partition(d)
    trained = np.zeros_like(labels)
    # Estimate grade distribution from the same panel on other clips, as a strong baseline.
    for f in np.unique(fold):
        tr = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        trained[test] = fit(K, tr, test, labels[tr])
    p["learned"] = trained
    return p


def simplify(kind, v):
    if kind == "exact":
        return v
    if kind == "presence":
        return (v > 0).astype(int)
    if kind == "strong":
        return (v == 2).astype(int)
    raise ValueError(kind)


def guesses(p, kind):
    label = simplify(kind, np.arange(3))
    trans = np.eye(label.max() + 1)[label]
    out = {k: (v @ trans).argmax(1) for k, v in p.items()}
    n = len(next(iter(p.values())))
    for c in np.unique(label):
        out[f"constant{c}"] = np.full(n, c)
    return out


def pool(array_list):
    # Sharp: every possible ordered pair can be selected independently for each clip.
    return [
        float(np.mean([fn(a) for a in array_list])) for fn in (np.min, np.mean, np.max)
    ]


def primary(human, models):
    options = [np.array(list(itertools.permutations(r, 2))) for r in human]
    agreement = [(x[:, 0] == x[:, 1]).astype(float) for x in options]
    out = dict(n=len(human), agreement=pool(agreement), model={})
    for name, v in models.items():
        hit = [(x == m).mean(1) for m, x in zip(v, options)]
        first = [(x[:, 0] == m).astype(float) for m, x in zip(v, options)]
        delta = [y - z for y, z in zip(agreement, hit)]
        du = [y - z for y, z in zip(agreement, first)]
        out["model"][name] = dict(
            machine=pool(hit),
            human_minus_machine=pool(delta),
            arbitrary_first_key_delta=pool(du),
        )
    return out


def ratio(terms):
    """Sharp min/max of a ratio over possible orders, via threshold feasibility."""
    width = max(len(t) for t in terms)
    arr = np.stack(
        [np.pad(t, ((0, width - len(t)), (0, 0)), mode="edge") for t in terms]
    )
    num = arr[..., 0]
    den = arr[..., 1]
    assert den.min(1).sum() > 0  # some items qualify whatever the order
    results = []
    for extremum in [np.min, np.max]:
        lo = -1.0
        hi = 1.0
        for j in range(40):
            mid = (lo + hi) * 0.5
            delta = extremum(num - mid * den, axis=1).sum()
            if delta > 0:
                lo = mid
            else:
                hi = mid
        results.append((lo + hi) * 0.5)
    return results


def third(human, models):
    options = []
    guard = []
    # Assign any possible grade to the missing third judge on two-rater items.
    # A sentinel -1 always misses a qualified key, and copying the first grade always matches.
    for r in human:
        if len(r) >= 3:
            rr = list(itertools.permutations(r, 3))
        else:
            rr = [(r[0], r[1], v) for v in [r[0], -1]]
        t = np.array(rr)
        options.append(t)
        guard.append(t[:, 0] == t[:, 1])
    passes = [(t[:, 0] == t[:, 2]).astype(float) for t in options]
    result = dict(
        human=ratio([np.column_stack([k * y, k]) for k, y in zip(guard, passes)])
    )
    for name, preds in models.items():
        match = [(t[:, 0] == p).astype(float) for t, p in zip(options, preds)]
        dif = [x - y for x, y in zip(passes, match)]
        result[name] = ratio([np.column_stack([k * v, k]) for k, v in zip(guard, dif)])
    return result


def study(maxsec):
    d = cases(maxsec)
    p = predict(d)
    out = {}
    for kind in ("exact", "presence", "strong"):
        h = [simplify(kind, g[g >= 0]) for g in d["human"]]
        models = guesses(p, kind)
        ans = primary(h, models)
        ans["third_on_two_agree"] = third(h, models)
        for cond in ("exactly_two", "three_or_more"):
            mask = np.array([(len(a) == 2) == (cond == "exactly_two") for a in h])
            hs = [h[i] for i in np.flatnonzero(mask)]
            ans[cond] = primary(hs, {k: v[mask] for k, v in models.items()})
        out[kind] = ans
    return out


if __name__ == "__main__":
    print(json.dumps({str(t): study(t) for t in (2, 3)}, indent=2, allow_nan=False))
