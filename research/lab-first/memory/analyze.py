"""Forecast delayed recognition and select between semantically matched images."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom, spearmanr


def intervals(diff, groups):
    if diff.ndim == 1:
        diff = diff[:, None]
    _, ind = np.unique(groups, return_inverse=True)
    n = ind.max() + 1
    weights = np.random.default_rng(540).multinomial(n, np.ones(n) / n, size=2500)
    agg = np.stack([np.bincount(ind, weights=v) for v in diff.T], 1)
    means = (weights @ agg) / (weights @ np.bincount(ind))[:, None]
    return np.vstack(
        [diff.mean(0), np.quantile(means, [0.025, 0.975], axis=0)]
    ).T.tolist()


def panel(source, k, priors):
    """Shrinkage fit only on calibration AMT participants, using disjoint later responses."""
    n = source[:, :, 0]
    a = source[:, :, 1]
    fraction = a / np.maximum(1, n)
    early = fraction[:, :-1]
    x = early - priors[:, :-1]
    y = fraction[:, 3:4] - priors[:, 3:4]
    num = x * y
    var = early * (1 - early)
    den = x * x + var * (n[:, :-1] - k) / (k * np.maximum(n[:, :-1] - 1, 1))
    present = (n[:, :-1] >= k) & (n[:, 3:4] > 0)
    return np.clip(
        (num * present).sum(0) / np.maximum((den * present).sum(0), 1e-9), 0, 1
    )


def match(groups, features):
    # Greedy nearest neighbor in an unlabelled visual feature space within the same group.
    output = []
    for g in np.unique(groups):
        ids = list(np.flatnonzero(groups == g))
        while len(ids) >= 2:
            i = ids.pop(0)
            j = int(np.argmax(features[ids] @ features[i]))
            output.append([i, ids.pop(j)])
    r = np.array(output)
    assert len(set(r.ravel())) == r.size
    return r.T


def update(data, j, k, mask):
    cnt = data["counts"][:, 1]
    q = cnt[mask, j]
    pc = data["pcal"]
    fold = data["fold"]
    weights = []
    for f in range(5):
        tr = fold == (f + 1) % 5
        w = panel(cnt[tr], k, pc[tr])
        weights.append(w[j])
    w = np.array(weights)[fold[mask]]
    num = np.arange(k + 1)
    mass = hypergeom.pmf(num, q[:, 0:1], q[:, 1:2], k)
    assert np.allclose(mass.sum(1), 1)
    p = data["p"][mask]
    posterior = p[:, 3:4] + w[:, None] * (num[None, :] / k - p[:, j : j + 1])
    return mass, np.clip(posterior, 0, 1), float(np.mean(w))


def risk(p, target, mass):
    return (mass * (p * p + target[:, None] * (1.0 - 2 * p))).sum(1)


def evaluate(data, cohort, j, k, minimum):
    ref = data["counts"][:, cohort, 3]
    src = data["counts"][:, 1, j]
    mask = (ref[:, 0] > 0) & (src[:, 0] >= minimum)
    rates = ref[mask, 1:] / ref[mask, 0:1]
    base = data["p"][mask, 3]
    mass, post, w = update(data, j, k, mask)
    before = risk(base[:, None], rates[:, 0], mass)
    after = risk(post, rates[:, 0], mass)
    groups = data["strata"][mask]
    left, right = match(groups, data["match"][mask].astype(float))
    assert np.all(groups[left] == groups[right])

    def signs(prob):
        return np.sign(prob[left] - prob[right])

    old = signs(base)

    def choose(p, t):
        s = np.sign(p[left, :, None] - t[right, None, :])
        return (mass[left, :, None] * mass[right, None, :] * s).sum(axis=(1, 2))

    pl = np.broadcast_to(base[:, None], post.shape)
    both = choose(post, post)
    single = (choose(pl, post) + choose(post, pl)) * 0.5
    opening = src[mask, 1] / src[mask, 0]
    lr = rates[left]
    rr = rates[right]
    delta = (lr - rr) / 2
    midpoint = (lr + rr) / 2
    out = {}
    ranks = {
        "random": np.zeros_like(old),
        "raw": signs(data["score"][mask]),
        "auto": old,
        "extra_each": both,
        "extra_one_side": single,
        "human_alone": signs(opening),
    }
    selected_net = {}
    for name, rank in ranks.items():
        vals = midpoint + rank[:, None] * delta
        out[name] = float(vals[:, 0].mean())
        selected_net[name] = float(np.mean(vals[:, 0] - vals[:, 1]))
    d = (both - old)[:, None] * delta
    hard = np.abs(base[left] - base[right]) <= np.quantile(
        np.abs(base[left] - base[right]), 1 / 3
    )
    group = groups[left]
    return {
        "items": int(mask.sum()),
        "pairs": len(left),
        "eligible_probes": int(src[mask, 0].sum()),
        "targets": int(ref[mask, 0].sum()),
        "hit_rate": opening.mean(),
        "late_rate": rates[:, 0].mean(),
        "weight": w,
        "brier": [before.mean(), after.mean()],
        "brier_change": intervals(after - before, groups)[0],
        "selected": out,
        "net": selected_net,
        "difference": intervals(d[:, 0], group)[0],
        "net_difference": intervals(d[:, 0] - d[:, 1], group)[0],
        "queried_one": intervals((single - old) * delta[:, 0], group)[0],
        "hard_difference": intervals(d[hard, 0], group[hard])[0],
    }


def run(tag):
    data = dict(np.load(tag + ".npz"))
    r = {}
    l = data["rates"]
    r["lag_curve"] = {i: list(map(int, v)) for i, v in enumerate(l) if v[0] > 0}
    counts = data["counts"][:, :, 3, :].sum(1)
    take = counts[:, 0] > 0
    y = counts[take, 1] / counts[take, 0]
    r["rank_corr"] = {
        name: float(spearmanr(x[take], y).statistic)
        for name, x in [("prior", data["p"][:, 3]), ("percept", data["score"])]
    }
    r["items"] = len(data["score"])
    for cohort in (0, 1):
        report = {}
        for name, j in [("early", 0), ("second", 1), ("middle", 2)]:
            for k, n in [(1, 1), (1, 3), (3, 3)]:
                if j > 0 and k == 1 and n == 1:
                    continue
                report[f"{name}_k{k}_min{n}"] = evaluate(data, cohort, j, k, n)
        if tag == "target":
            for k in [1, 3, 10, 20]:
                report[f"middle_k{k}_min20"] = evaluate(data, cohort, 2, k, 20)
        r["students" if cohort == 0 else "AMT"] = report
    return r


if __name__ == "__main__":
    result = {k: run(k) for k in ["vigilance", "target"]}
    Path("result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
