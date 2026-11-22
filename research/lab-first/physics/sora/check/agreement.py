"""Exact ten-vote screen probabilities and residual human agreement."""

import numpy as np
from scipy.stats import hypergeom

from priors import boot, crossfit, interval, load, write


def events(d, cutoff=8, size=10, high=4):
    n = d["n"][:, None]
    m = d["counts"][:, high - 1 :].sum(1, keepdims=True)
    k = np.arange(size + 1)[None, :]
    prob = hypergeom.pmf(k, n, m, size)
    np.testing.assert_allclose(prob.sum(1), 1)
    pos = k >= cutoff
    neg = k <= size - cutoff
    good = pos | neg
    prob *= good
    left = n - size
    matches = np.clip(np.where(pos, m - k, left - m + k), 0, left)
    one = matches / left
    three = hypergeom.sf(1, left, matches, 3)
    same = hypergeom.sf(2, left, matches, 3)
    repeat = (
        hypergeom.sf(cutoff - 1, left, matches, size)
        if size <= 15
        else np.zeros_like(three)
    )

    def summation(x):
        return np.column_stack([(x * mask).sum(1) for mask in (neg, pos)])

    stats = dict(human=one, majority3=three, all3=same, at_least_80pct_left=one >= 0.8)
    if size <= 15:
        stats["repeat_screen"] = repeat
    return summation(prob), {k: summation(prob * x) for k, x in stats.items()}


def threshold(x, mass, balanced):
    m = mass.copy()
    if balanced and m.sum(0).min() > 0:
        m = m / m.sum(0)
    vals = np.sort(np.unique(x))
    thresholds = np.r_[-1.0e3, (vals[1:] + vals[:-1]) * 0.5, 1.0e3]
    accept = x[None, :] >= thresholds[:, None]
    return thresholds[np.argmax(accept @ (m[:, 1] - m[:, 0]))]


def decisions(d, cache, mass, high=4):
    labels = {}
    for k, x in d["z"].items():
        if k.startswith("codex"):
            labels[k] = x >= high
        if k == "ppe" and high == 4:
            labels[k] = d["ppe_accept"]
    for tag in ("qwen_full", "qwen_short"):
        prob = d[tag + "_prob"]
        labels[tag] = prob.argmax(1) + 1 >= high
        labels[tag + "_mass"] = prob[:, high - 1 :].sum(1) >= 0.5
    for k, (est, oof, _) in cache.items():
        p = est[:, high - 1 :].sum(1)
        for balanced in (False, True):
            pred = np.zeros(len(p), bool)
            for f in range(5):
                test = d["folds"] == f
                cut = threshold(oof[f][:, high - 1 :].sum(1), mass[~test], balanced)
                pred[test] = p[test] >= cut
            labels[k + ("_balanced" if balanced else "")] = pred
    # Single-specialist calibration on train folds, independent of the selector.
    for k in ["phyprobe", "ppe"]:
        if k in d["z"]:
            z = d["z"][k]
            for balanced in (False, True):
                pred = np.zeros(len(z), bool)
                for f in range(5):
                    te = d["folds"] == f
                    pred[te] = z[te] >= threshold(z[~te], mass[~te], balanced)
                labels[k + ("_balanced" if balanced else "_calibrated")] = pred
    labels["constant_low"] = np.zeros(len(mass), bool)
    labels["constant_high"] = np.ones(len(mass), bool)
    return labels


def summarize(w, mass, items):
    cols = np.stack([mass, *items.values()], axis=1)
    estimates = (w @ cols.reshape(len(cols), -1)).reshape(len(w), -1, 2)
    sizes = estimates[:, 0, :]
    vals = estimates[:, 1:, :]
    all = vals.sum(2) / sizes.sum(1, keepdims=True)
    per = np.divide(
        vals,
        sizes[:, None, :],
        out=np.full_like(vals, np.nan),
        where=sizes[:, None, :] > 0,
    )
    result = {
        "expected_items": float(sizes[0].sum()),
        "expected_low_high": sizes[0].tolist(),
        "coverage": interval(sizes.sum(1) / w.sum(1)),
        "prob_zero_items": float(np.prod(1 - mass.sum(1))),
        "prob_zero_high": float(np.prod(1 - mass[:, 1])),
        "methods": {},
    }
    for j, k in enumerate(items):
        v = per[:, j, :]
        res = {
            "agreement": interval(all[:, j]),
            "low_high": [None if np.isnan(z) else z for z in v[0]],
        }
        if min(sizes[0]) > 0:
            res["balanced"] = interval(v.mean(1))
        if k in (
            "auto",
            "auto_balanced",
            "qwen_full",
            "codex_full",
            "without_codex",
            "without_qwen",
            "constant_low",
        ):
            assert list(items)[0] == "human"
            res["human_minus_model"] = interval(all[:, 0] - all[:, j])
            if min(sizes[0]) > 0:
                res["balanced_human_minus_model"] = interval((per[:, 0] - v).mean(1))
        result["methods"][k] = res
    return result


def selector(d):
    return "codex_full" if "codex_full" in d["z"] else "codex_short"


def run(d, cache, w, threshold, size, high):
    mass, h = events(d, threshold, size, high)
    raw = decisions(d, cache, mass, high)
    x = {k: np.column_stack([~v, v]) * mass for k, v in raw.items()}
    all_items = {**h, **x}
    result = {"all": summarize(w, mass, all_items)}
    if size == 10 and high == 4:
        for family, which in [("codex", selector(d)), ("qwen", "qwen_full")]:
            keep = np.column_stack([raw[which], ~raw[which]])
            good = {
                k: v * keep
                for k, v in all_items.items()
                if k in h
                or (
                    not k.startswith((family, "auto", "without_"))
                    or k.startswith("without_" + family)
                )
            }
            result[family + "_fails"] = summarize(w, mass * keep, good)
    return result


def ordinal(d, cut):
    # For cut>=8 of 10 at most one of five exact options qualifies.
    count = d["counts"]
    n = d["n"][:, None, None]
    s = np.arange(cut, 11)[None, None, :]
    pr = hypergeom.pmf(s, n, count[:, :, None], 10)
    p = pr.sum(2)
    success = np.sum(pr * ((count[:, :, None] - s) / (n - 10)))
    return dict(
        expected_items=p.sum(),
        expected_per_key=p.sum(0).tolist(),
        human=success / p.sum(),
    )


def main():
    d = load()
    w = boot(d)
    cache = {
        "auto": crossfit(d),
        "without_codex": crossfit(d, "codex"),
        "without_qwen": crossfit(d, "qwen"),
    }
    result = {
        "calibrations": {k: v[2] for k, v in cache.items()},
        "selector": selector(d),
    }
    for high, size in ((4, 10), (3, 10), (5, 10), (2, 10), (4, 20)):
        for cut in (0.8, 0.9, 1):
            t = int(round(size * cut))
            result[f"high{high}_{t}of{size}"] = run(d, cache, w, t, size, high)
    result["five_way"] = {j: ordinal(d, j) for j in (8, 9, 10)}
    write("agreement.json", result)


if __name__ == "__main__":
    main()
