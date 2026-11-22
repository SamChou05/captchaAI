"""Value of screening one response for a held-out Sora clip, estimated from disjoint votes."""

import json
import sys

import numpy as np
from scipy.stats import qmc

SCALE = np.arange(1.0, 6.0)
POS = (SCALE >= 4).astype(float)
POLICIES = ["base", "random", "Q1", "Q2", "Q3", "Q4", "weighted"]


def distribute(votes, scores, refpolicy, policy):
    """Return clip x probe rating x target rating joint probabilities."""
    cut = np.nanquantile(scores, [0.25, 0.5, 0.75])
    matrices = []
    empty = []
    for row, sc in zip(votes, scores, strict=True):
        sc = sc[row > 0]
        enc = np.eye(5)[row[row > 0] - 1]
        quartile = np.searchsorted(cut, sc, side="right")
        target = (
            np.ones(len(sc)) if refpolicy == "all" else (quartile == 3).astype(float)
        )
        assert target.sum() >= 2
        target /= target.sum()
        if policy in ["base", "random"]:
            prob = np.ones(len(sc))
        elif policy == "weighted":
            prob = sc
        else:
            prob = (quartile == int(policy[1:]) - 1).astype(float)
        # One column per potential held-out reference. Zero the diagonal before normalizing.
        other = 1 - np.eye(len(sc))
        mass = prob[:, None] * other
        fallback = mass.sum(0) == 0
        empty.append(fallback @ target)
        mass[:, fallback] = other[:, fallback]
        mass = mass / mass.sum(0) * target
        assert np.trace(mass) == 0 and np.allclose(mass.sum(0), target)
        matrices.append(enc.T @ mass @ enc)
    return np.array(matrices), float(np.mean(empty))


def diagnostics(joint, weights):
    """Accord of one probe and independent reference, with an equal weight per clip."""
    withins = weights @ joint.reshape(len(joint), 25) / weights.sum(1, keepdims=True)
    observed = withins.reshape(-1, 5, 5)
    probe = observed.sum(2)
    target = observed.sum(1)
    ex, ey = probe @ SCALE, target @ SCALE
    vx, vy = probe @ SCALE**2 - ex**2, target @ SCALE**2 - ey**2
    cov = (SCALE @ observed) @ SCALE - ex * ey
    independent = vx + vy + (ex - ey) ** 2
    return {
        "mean": ex,
        "var": vx,
        "corr": cov / np.sqrt(vx * vy),
        "quadratic_kappa": 2 * cov / independent,
        "exact_match": np.trace(observed, axis1=1, axis2=2),
        "mse": independent - 2 * cov,
    }


def fit(x, joint, probe, folds, weights, dino_dim=0):
    """Weighted least squares on all disjoint probe-to-reference pairs. One unit per clip.
    The algebra below is equivalent to ridge after centering/scaling with training-only SD.
    """
    freq = joint.sum(2)
    response = joint @ SCALE
    mean = response.sum(1)
    ex = freq @ SCALE
    z = np.column_stack([np.ones(len(x)), x])
    if probe:
        z = np.column_stack([z, ex])
    rhs = z * mean[:, None]
    if probe:
        rhs[:, -1] = response @ SCALE
    output = np.empty((len(weights), len(z), 5))
    coef = []
    for f in np.unique(folds):
        test = folds == f
        w = weights * (~test)
        total = w.sum(1)
        gram = z.T @ (z * w[:, :, None])
        if probe:
            gram[:, -1, -1] += w @ (freq @ SCALE**2 - ex**2)
        var = np.maximum(
            gram.diagonal(axis1=1, axis2=2) / total[:, None]
            - (gram[:, 0, :] / total[:, None]) ** 2,
            1e-12,
        )
        if dino_dim:
            ix = slice(1 + x.shape[1] - dino_dim, 1 + x.shape[1])
            var[:, ix] = var[:, ix].sum(1, keepdims=True)
        var[:, 0] = 0.0
        idx = np.arange(len(z[0]))
        gram[:, idx, idx] += 10 * var
        beta = np.linalg.solve(gram, (w @ rhs)[:, :, None])[:, :, 0]
        if probe:
            output[:, test] = (beta[:, :-1] @ z[test, :-1].T)[:, :, None] + beta[
                :, -1, None, None
            ] * SCALE
            coef.append(beta[0, -1])
        else:
            output[:, test] = (beta @ z[test].T)[:, :, None]
    assert np.all(np.isfinite(output))
    return output, coef


def exact_selection(score, freq):
    """Inclusion probability for each possible clip score in the top half.
    For a candidate score, the number of other scores exceeding it has a
    Poisson-binomial distribution. Independent draws across clips.
    """
    n = len(score)
    cutoff = n // 2
    # No cross-item ties in the continuous predictions (test this).
    equal = score[:, :, None, None] == score[None, None, :, :]
    assert not np.any(equal & ~np.eye(n, dtype=bool)[:, None, :, None])
    larger = score[:, :, None, None] < score[None, None, :, :]
    prob = (larger * freq).sum(-1)
    ix = np.arange(n)
    prob[ix, :, ix] = 0.0
    dist = np.zeros((n, 5, cutoff))
    dist[:, :, 0] = 1.0
    for p in np.moveaxis(prob, -1, 0):
        p = p[:, :, None]
        dist[:, :, 1:] = dist[:, :, 1:] * (1 - p) + dist[:, :, :-1] * p
        dist[:, :, 0] *= 1 - p[:, :, 0]
    keep = dist.sum(-1)
    assert np.isclose((keep * freq).sum(), cutoff)
    return keep


def exact_mse(pred, joint, weights):
    prob = joint.sum(2)
    values = (pred**2 * prob - 2 * pred * (joint @ SCALE)).sum(2) + joint.sum(
        1
    ) @ SCALE**2
    return (weights * values).sum(1) / weights.sum(1)


def point(pred, joint, folds):
    mask = np.zeros_like(joint.sum(2))
    for f in np.unique(folds):
        i = folds == f
        mask[i] = exact_selection(pred[i], joint[i].sum(2))
    retained = (mask[:, :, None] * joint).sum((0, 1)) * 2 / len(joint)
    mse = exact_mse(pred[None], joint, np.ones((1, len(joint))))[0]
    return {
        "retained_mean": retained @ SCALE,
        "retained_positive": retained @ POS,
        "mse": mse,
    }


def weights_by_prompt(groups, folds, count):
    rng = np.random.default_rng(42)
    weights = np.zeros((count, len(groups)), np.int16)
    for f in np.unique(folds):
        idx = folds == f
        ids, inv = np.unique(groups[idx], return_inverse=True)
        samples = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=count)
        weights[:, idx] = samples[:, inv]
    return weights


def retained_counts(scores, counts):
    """Top half of a weighted sample, in original item order for each draw."""
    order = np.argsort(-scores, axis=-1)
    expansion = np.take_along_axis(counts[:, None, :], order, axis=-1)
    cumulative = np.cumsum(expansion, axis=-1)
    threshold = counts.sum(-1)[:, None, None] / 2
    retain = np.minimum(expansion, np.maximum(0, threshold - cumulative + expansion))
    selected = np.empty_like(retain)
    np.put_along_axis(selected, order, retain, axis=-1)
    return selected


def simulated_means(pred, joint, folds, weights, unif):
    # Integrate out held-out rating conditional on sampled probe for precise simulation.
    mass = joint.sum(2)
    loc = (mass.cumsum(1)[None, :, :] < unif[:, :, None]).sum(2)
    cond = joint / np.maximum(mass[:, :, None], 1e-12)
    mean = cond @ SCALE
    positive = cond @ POS
    sums = np.zeros((2, len(weights)))
    for f in np.unique(folds):
        ix = np.flatnonzero(folds == f)
        probe = loc[:, ix]
        yy = [values[ix, probe] for values in (mean, positive)]
        for start in range(0, len(weights), 32):
            bs = slice(start, start + 32)
            vals = pred[bs, ix, probe]
            selected = retained_counts(vals, weights[bs, ix])
            for j, y in enumerate(yy):
                sums[j, bs] += (selected * y[None]).sum(2).mean(1)
    quality = sums * 2 / weights.sum(-1)
    return {
        "retained_mean": quality[0],
        "retained_positive": quality[1],
        "mse": exact_mse(pred, joint, weights),
    }


def paired(x, y, sample, compare):
    return {
        metric: [
            float(x[metric] - y[metric]),
            *np.quantile(sample[metric] - compare[metric], [0.025, 0.975]).tolist(),
        ]
        for metric in x
    }


def inspect(data, votes, refpolicy, weights):
    scores = votes["score"]
    folds = data["folds"]
    ctrl = data["ratings"]
    n = len(ctrl)
    whole = np.ones((1, n))
    single, raw, exact, est, coef, fallback = {}, {}, {}, {}, {}, {}
    dino = {}
    eig, u = np.linalg.eigh(data["dino"].astype(float))
    feats = np.column_stack([ctrl, u * np.sqrt(np.maximum(eig, 0))])
    unif = qmc.Sobol(n, seed=549).random_base2(7)
    for name in POLICIES:
        joint, fallback[name] = distribute(votes["ratings"], scores, refpolicy, name)
        if name == "base":
            endpoint = joint.sum(1)
        assert np.allclose(joint.sum(1), endpoint)
        fitted, coef[name] = fit(ctrl, joint, name != "base", folds, whole)
        exact[name] = point(fitted[0], joint, folds)
        if name != "base":
            single[name] = {k: v[0] for k, v in diagnostics(joint, whole).items()}
        if name in ["base", "random", "Q4"]:
            z, _ = fit(feats, joint, name != "base", folds, whole, n)
            dino[name] = point(z[0], joint, folds)
        if len(weights) and name in ["base", "random", "Q4", "weighted"]:
            if name != "base":
                raw[name] = diagnostics(joint, weights)
            boot, _ = fit(ctrl, joint, name != "base", folds, weights)
            # Baseline ignores the probe. Integrate the marginal target exactly.
            if name == "base":
                base_joint = np.zeros_like(joint)
                base_joint[:, 0] = endpoint
                est[name] = simulated_means(boot, base_joint, folds, weights, unif[:1])
            else:
                est[name] = simulated_means(boot, joint, folds, weights, unif)
    ci = {}
    if len(weights):
        for m, b in [
            ("random", "base"),
            ("Q4", "base"),
            ("Q4", "random"),
            ("weighted", "base"),
            ("weighted", "random"),
        ]:
            ci[m + "_vs_" + b] = paired(exact[m], exact[b], est[m], est[b])
        ci["raw_Q4_vs_random"] = paired(
            single["Q4"], single["random"], raw["Q4"], raw["random"]
        )
    return {
        "overall_mean": (endpoint @ SCALE).mean(),
        "direct": single,
        "selection": exact,
        "probe_slopes": coef,
        "intervals": ci,
        "with_dino": dino,
        "fallback": fallback,
    }


def main():
    d = dict(np.load(sys.argv[1]))
    v = dict(np.load(sys.argv[2]))
    count = int(sys.argv[3])
    assert np.array_equal(d["ids"], v["ids"])
    assert np.array_equal(d["counts"], (v["ratings"][:, :, None] == SCALE).sum(1))
    scores = v["score"]
    q = np.nanquantile(scores, [0, 0.25, 0.5, 0.75, 1])
    high = (scores >= q[-2]).sum(1)
    assert high.min() >= 2
    weights = weights_by_prompt(d["groups"], d["folds"], count)
    out = {
        "models": d["rating_names"].tolist(),
        "percentiles": q.tolist(),
        "high_count": int(high.sum()),
        "high_per_clip": [int(high.min()), float(np.median(high)), int(high.max())],
        "bootstraps": count,
        "probes": int(d["counts"].sum()),
        "clips": len(d["ids"]),
        "prompts": len(np.unique(d["groups"])),
    }
    for r in ["all", "high"]:
        out[r] = inspect(d, v, r, weights)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
