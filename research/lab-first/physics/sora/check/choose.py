"""Operational comparison of two independently screened clips from one test fold."""

import numpy as np

from posterior import learn, predict
from priors import POS, RATING, boot, crossfit, interval, load, write


def generate(d, fit, rng, num):
    n = len(d["ids"])
    source, global_, cfg = fit
    dshape = n, num
    response = {}
    for name in [
        "base",
        "auto",
        "full1",
        "bin1",
        "full3",
        "bin3",
        "y",
        "eligible",
        "pass1",
        "pass3",
    ]:
        response[name] = np.zeros(dshape)
    for i, (c, f) in enumerate(zip(d["counts"], d["folds"])):
        # Uniform draws without replacement using category counts.
        screen = rng.multivariate_hypergeometric(c, 10, size=num)
        rest = c - screen
        add = np.zeros_like(rest)
        key = screen @ POS >= 8
        eligible = key | (screen @ POS <= 2)
        response["eligible"][i] = eligible
        for k in (1, 2, 3):
            rank = rng.integers(c.sum() - 10 - k + 1, size=num)
            category = (rest.cumsum(1) <= rank[:, None]).sum(1)
            add[np.arange(num), category] += 1
            rest[np.arange(num), category] -= 1
            if k not in (1, 3):
                continue
            values = predict(source[i], global_[i], cfg[f], screen, add, k)
            response["auto"][i] = values["auto"] @ RATING
            response["base"][i] = values["auto10"] @ RATING
            response[f"bin{k}"][i] = values["binary"] @ RATING
            response[f"full{k}"][i] = values["numeric"] @ RATING
            response[f"pass{k}"][i] = eligible & (add @ POS == k * key)
        response["y"][i] = rest @ RATING / (c.sum() - 13)
    return response


def scores(d, pairs, x):
    a, b = pairs
    n = len(a)
    results = {}
    names = ["auto", "base", "bin1", "full1", "bin3", "full3"]
    for begin in range(0, n, 32):
        ix = slice(begin, begin + 32)
        l, r = a[ix], b[ix]
        yl, yr = x["y"][l], x["y"][r]
        quality = {}
        for method in names:
            delta = x[method][l] - x[method][r]
            quality[method] = (yl + yr + np.sign(delta) * (yl - yr)) * 0.5
        for cond in ("eligible", "pass1", "pass3"):
            if cond not in results:
                results[cond] = np.zeros((n, 1 + len(names)))
            use = x[cond][l] * x[cond][r]
            stats = results[cond]
            stats[ix, 0] = use.sum(1)
            for j, key in enumerate(names, 1):
                stats[ix, j] = (quality[key] * use).sum(1)
    return results, names


def main():
    d = load()
    fit = learn(d, crossfit(d))
    rng = np.random.default_rng(23712)
    a, b = np.where(
        np.triu(
            (d["folds"][:, None] == d["folds"]) & (d["groups"][:, None] != d["groups"]),
            1,
        )
    )
    blocks = []
    for j in range(8):
        models = generate(d, fit, rng, 1024)
        result, names = scores(d, (a, b), models)
        blocks.append(result)
    w = boot(d)[:2001]
    weights = w[:, a] * w[:, b]
    out = {}
    for tag in result:
        v = np.stack([x[tag] for x in blocks])
        all_ = weights @ v.sum(0)
        quality = all_[:, 1:] / all_[:, [0]]
        per = v.sum(1)
        per = per[:, 1:] / per[:, [0]]
        cols = (
            names
            if tag == "eligible"
            else ["auto", "base", "bin" + tag[-1], "full" + tag[-1]]
        )
        gains = {}
        for k in ("1", "3"):
            if "full" + k not in cols:
                continue
            i = names.index("full" + k)
            for m in ("base", "bin" + k):
                j = names.index(m)
                gains["full" + k + " vs " + m] = dict(
                    interval=interval(quality[:, i] - quality[:, j]),
                    simulation_se=float(
                        (per[:, i] - per[:, j]).std(ddof=1) / np.sqrt(len(per))
                    ),
                )
        out[tag] = dict(
            expected_pairs_per_draw=all_[0, 0] / 8192,
            methods={k: quality[0, names.index(k)] for k in cols},
            gains=gains,
        )
    write("choose.json", out)


if __name__ == "__main__":
    main()
