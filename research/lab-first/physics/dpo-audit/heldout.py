"""Hold one jointly exposed rater out of each reconstructed decision."""

from collections import Counter
from itertools import combinations

import numpy as np

from data import AXES, build, load, save_json

MARGINS = [0, 1, 2, 3, 4, 6]
SCALE = np.array(MARGINS)


def sums(v, k):
    return np.array(list(combinations(v, k))).sum(1)


def options(x, y, k):
    if k == "rest":
        # Work on rational gaps; preserve inclusive threshold boundaries.
        a = np.sum(x, axis=0) * len(y)
        b = np.sum(y, axis=0) * len(x)
        return (a - b)[None, :], len(x) * len(y)
    a = sums(x, k)
    b = sums(y, k)
    return (a[:, None] - b).reshape(-1, 3), k


def collect():
    scores, _, groups = build(load())
    records = []
    for (a, b), panel in groups.items():
        x = scores[a]
        y = scores[b]
        total = min(len(x), len(y)) - 1
        if total < 1:
            continue
        for u in panel:
            truth = sum(x[u]) - sum(y[u])
            xc = [v for who, v in x.items() if who != u]
            yc = [v for who, v in y.items() if who != u]
            arms = {}
            for k in [1, 2, 3, "rest"]:
                if k != "rest" and k > total:
                    continue
                d, den = options(xc, yc, k)
                full = d.sum(1)
                stages = (np.abs(full)[:, None] >= den * SCALE) & (full[:, None] != 0)
                for margin, g in zip(MARGINS, stages.T):
                    arms[f"{k}@{margin}"] = stats(full, g, truth)
                arms[f"{k}@all"] = stats(full, np.ones(len(full), bool), truth)
                if k not in [2, "rest"]:
                    continue
                ok = np.abs(full) >= den
                for j, axis in enumerate(AXES):
                    red = full - d[:, j]
                    eligible = 3 * abs(red) >= 2 * den
                    reverse = (red * full) < 0
                    prefix = f"{k}_{axis}"
                    arms[prefix + "_drop"] = stats(red, eligible, truth)
                    arms[prefix + "_full_unique"] = stats(
                        full, ok & (~eligible | reverse), truth
                    )
                    arms[prefix + "_drop_unique"] = stats(
                        red, eligible & (~ok | reverse), truth
                    )
            records.append(
                dict(prompt=a[0], person=u, maximum=total, pair=(a, b), arms=arms)
            )
    return records


def stats(gap, keep, truth):
    decision = np.sign(gap[keep])
    margin = decision * truth
    v = [keep.sum(), np.sum(margin > 0), np.sum(margin == 0), margin.sum()]
    return np.array(v) / len(gap)


def interval(x):
    return [x[0], *np.nanquantile(x[1:], [0.025, 0.975])]


def sample(z, unique=False):
    prompts, ix = np.unique([x["prompt"] for x in z], return_inverse=True)
    people, ids = np.unique([x["person"] for x in z], return_inverse=True)
    rng = np.random.default_rng(245)
    w = rng.multinomial(len(prompts), np.ones(len(prompts)) / len(prompts), size=4000)
    w = np.vstack([np.ones(len(prompts)), w])
    ns = Counter(v["pair"] for v in z)
    input_weights = np.array([1.0 / ns[r["pair"]] if unique else 1 for r in z])
    nominal = set.intersection(*(set(v["arms"]) for v in z))
    keys = sorted(nominal)
    raw = np.stack([[v["arms"][k] for k in keys] for v in z])

    def sums():
        mass = w @ np.bincount(ix, weights=input_weights)
        cells = raw.reshape(len(z), -1) * input_weights[:, None]
        agg = np.zeros((len(prompts), cells.shape[1]))
        np.add.at(agg, ix, cells)
        return (w @ agg / mass[:, None]).reshape(len(w), len(keys), -1)

    t = sums()
    results = {}
    rates = {}
    for i, k in enumerate(keys):
        coverage, success, tied, gap = t[:, i].T
        if coverage[0] == 0:
            continue
        with np.errstate(invalid="ignore"):
            hit = success / coverage
            tie = tied / coverage
            signed = gap / coverage
            balanced = hit + tie / 2
        rates[k] = balanced
        results[k] = dict(
            coverage=coverage[0],
            agreement=interval(balanced),
            win=hit[0],
            tie=tie[0],
            reverse=1 - hit[0] - tie[0],
            mean_signed_margin=signed[0],
        )
    comps = [
        ("2@all", "1@all"),
        ("2@1", "1@1"),
        ("3@1", "2@1"),
        ("2@2", "2@1"),
        ("2@3", "2@1"),
        ("2@4", "2@1"),
    ]
    comps.extend(("2@1", f"2_{axis}_drop") for axis in AXES)
    gains = {
        a + " vs " + b: interval(rates[a] - rates[b])
        for a, b in comps
        if a in rates and b in rates
    }
    # Additional uncertainty from reuse of the same held-out reviewer across prompts.
    crossed = {}
    if "2@1" in keys:
        short = ["1@1", "2@1", "2@3", "1@all", "2@all"]
        mat = raw[:, [keys.index(k) for k in short]].reshape(len(ix), -1)
        draws = []
        for _ in range(20):
            ps = rng.exponential(size=(100, len(prompts)))[:, ix]
            people_weight = rng.exponential(size=(100, len(people)))[:, ids]
            sim = ((ps * people_weight * input_weights) @ mat).reshape(
                100, len(short), 4
            )
            draws.append((sim[:, :, 1] + 0.5 * sim[:, :, 2]) / sim[:, :, 0])
        sim = np.vstack(draws)
        for x, y in comps[:6]:
            if x in short and y in short:
                delta = sim[:, short.index(x)] - sim[:, short.index(y)]
                crossed[x + " vs " + y] = np.quantile(delta, [0.025, 0.975]).tolist()
    return dict(
        prompts=len(prompts),
        raters=len(people),
        distinct_pairs=len(ns),
        display_occurrences=len(z),
        methods=results,
        gains=gains,
        crossed=crossed,
    )


def main():
    z = collect()
    data = {}
    for k in [1, 2, 3]:
        rows = [x for x in z if x["maximum"] >= k]
        data[str(k)] = sample(rows)
        if k == 2:
            data["distinct"] = sample(rows, True)
    save_json("heldout.json", data)


if __name__ == "__main__":
    main()
