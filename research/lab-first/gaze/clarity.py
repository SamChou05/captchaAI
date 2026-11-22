"""Does one reported object tell us whether someone else sees the intended gaze?"""

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import solve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solver import predictions
from source import ROOT, load


def roles(d):
    n = d["count"]
    h = (d["labels"][:, None] == d["click"]).astype(float)
    h[d["click"] < 0] = np.nan
    # Each observer serves equally often as evaluator, globally disjoint from
    # the remaining participants in the same rotation. Shuffle list-specific
    # schedules independently to avoid coupling the raters in different lists.
    rng = np.random.default_rng(49021)
    pos = np.empty((len(h), 12), int)
    for k in np.unique(d["lists"]):
        mask = d["lists"] == k
        pos[mask] = rng.permutation(np.arange(12) % n[mask][0])
    z = np.take_along_axis(h, pos, 1)
    q = (np.nansum(h, 1)[:, None] - z) / (n[:, None] - 1)
    return z, q


def kernel(x):
    # Ridge regression on a sum of linear and Gaussian kernels.
    x = np.nan_to_num(x.astype("float64"))
    x = (x - x.mean(0)) / x.std(0).clip(0.005)
    x = x.clip(-4, 4)
    dot = x @ x.T / x.shape[1]
    v = np.diag(dot)
    dist = v[:, None] + v[None, :] - 2 * dot
    return dot + np.exp(-0.5 * dist)


def krr(gram, train, test, y):
    a = gram[np.ix_(train, train)].copy()
    a.flat[:: len(a) + 1] += 7
    mean = y.mean(0)
    w = solve(a, y - mean, assume_a="pos")
    return np.clip(gram[np.ix_(test, train)] @ w + mean, 0.005, 0.995)


def inputs(d, fold, outer, score, control):
    train = fold != outer
    # Predictions for test cases use a solver trained on both other folds.
    # Predictions on train cases use a solver trained only on its other fold.
    idx = np.arange(len(fold))
    which = np.where(train, 3 + (3 - outer - fold), outer)
    infer = score[which, idx].astype(float)
    at = infer[idx, d["labels"]].copy()
    infer[idx, d["labels"]] = -100
    margin = at - infer.max(1)
    return {
        "scene": control[:, :10],
        "specialists": control,
        "adapted": np.column_stack([control, at, margin, margin > 0]),
    }


def learn(fold, X, q, n):
    models = {k: np.zeros_like(q) for k in X[0]}
    weights = {k: np.zeros_like(q) for k in X[0]}
    for f, sets in enumerate(X):
        train = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        for k, x in sets.items():
            gram = kernel(x)
            pred = krr(gram, train, test, q[train])
            models[k][test] = pred
            # OOF probabilities calibrate the weight of an additional click.
            res = np.zeros_like(q)
            for g in range(3):
                if g == f:
                    continue
                ref = np.flatnonzero(fold == g)
                prior = np.flatnonzero((fold != g) & (fold != f))
                res[ref] = krr(gram, prior, ref, q[prior])
            valid = (fold != f) & (n >= 3)
            m = n[valid, None] - 1
            err = (res[valid] - q[valid]) ** 2
            bvar = q[valid] * (1 - q[valid])
            w = np.sum(err - bvar / (m - 1), 0) / np.sum(err + bvar, 0)
            weights[k][test] = np.clip(w, 0, 1)
    return models, weights


def pairs(d, same=False):
    blocks = defaultdict(list)
    for i, m in enumerate(d["meta"]):
        k = tuple(m[f] for f in ["Actor", "Candidates", "Proximity", "label"])
        blocks[k].append(i)
    pairs = []
    for block, ids in enumerate(blocks.values()):
        for i, j in itertools.permutations(ids, 2):
            if (d["meta"][i]["Angle"] == d["meta"][j]["Angle"]) == same:
                pairs.append((block, i, j))
    return np.array(pairs).T


def higher(a, b):
    return 0.5 + 0.5 * np.sign(a - b)


def utility(prob, truth, i, j):
    return (prob * truth[i] + (1 - prob) * truth[j]).mean(-1)


def ci(gain, ids, weight=None):
    groups, g = np.unique(ids, return_inverse=True)
    w = np.ones(len(gain)) if weight is None else weight
    num = np.bincount(g, weights=gain * w)
    den = np.bincount(g, weights=w)
    ix = np.random.default_rng(6745).integers(len(groups), size=(4000, len(groups)))
    val = num[ix].sum(-1) / den[ix].sum(-1)
    return [
        float(np.sum(num) / np.sum(den)),
        *np.quantile(val, [0.025, 0.975]).tolist(),
    ]


def crossed(gain, setup, assignment, weight=None):
    # Two-way cluster bootstrap over object setups and participant lists.
    _, s = np.unique(setup, return_inverse=True)
    _, a = np.unique(assignment, return_inverse=True)
    w = np.ones(len(gain)) if weight is None else weight
    dims = (s.max() + 1, a.max() + 1)
    num = np.zeros(dims)
    den = np.zeros(dims)
    np.add.at(num, (s, a), gain * w)
    np.add.at(den, (s, a), w)
    rng = np.random.default_rng(7281)
    counts = [rng.multinomial(n, np.full(n, 1 / n), size=4000) for n in dims]
    val = ((counts[0] @ num) * counts[1]).sum(-1)
    weight_sum = ((counts[0] @ den) * counts[1]).sum(-1)
    return [
        float(np.sum(num) / np.sum(den)),
        *np.quantile(
            val[weight_sum > 0] / weight_sum[weight_sum > 0], [0.025, 0.975]
        ).tolist(),
    ]


def policy(base, after, d, i, block):
    # Give each actor/setup/spacing/intended-object group unit weight.
    _, inv, count = np.unique(block, return_counts=True, return_inverse=True)
    w = 1 / count[inv]
    delta = (after - base) * 100
    return {
        "n_blocks": len(count),
        "directed_pairs": len(i),
        "before": np.average(base, weights=w),
        "after": np.average(after, weights=w),
        "gain_pp": ci(delta, d["setups"][i], w),
        "crossed_pp": crossed(delta, d["setups"][i], d["lists"][i], w),
    }


def result(d, all_pairs, z, q, p, w, nclick, subset):
    if nclick == 3:
        w = 3 * w / (1 + 2 * w)
    live = p + w * (q - p)
    before = ((p - z) ** 2).mean(-1)
    extra_variance = w * w * q * (1 - q) if nclick == 1 else 0
    after = (((live - z) ** 2) + extra_variance).mean(-1)
    block, i, j = all_pairs
    keep = subset[i]
    block, i, j = [s[keep] for s in (block, i, j)]
    pairbase = utility(higher(p[i], p[j]), z, i, j)
    if nclick == 3:
        one = higher(live[i], p[j])
    else:
        # Only the first image gets the query. For one person, integrate over
        # every possible actual click from the non-evaluation people.
        no = (1 - w) * p
        yes = no + w
        one = q[i] * higher(yes[i], p[j]) + (1 - q[i]) * higher(no[i], p[j])
    changed = utility(one, z, i, j)
    choices = policy(pairbase, changed, d, i, block)
    return {
        "n": int(subset.sum()),
        "before": before[subset].mean(),
        "after": after[subset].mean(),
        "w": w[subset].mean(),
        "gain": ci((before - after)[subset], d["setups"][subset]),
        "crossed": crossed(
            (before - after)[subset], d["setups"][subset], d["lists"][subset]
        ),
        "choice": choices,
    }


def transfer(d, all_pairs, fold, X, z, q, repeats=48):
    rng = np.random.default_rng(71688)
    methods = ["base", "self32", "human32", "triple32", "shuffle32", "human96"]
    n, roles = z.shape
    losses = {k: np.zeros(n) for k in methods}
    block, i, j = all_pairs
    utility_sum = {k: np.zeros(len(i)) for k in methods}
    for f in range(3):
        test = np.flatnonzero(fold == f)
        gram = kernel(X[f]["adapted"])
        mask = fold[i] == f
        assert np.array_equal(mask, fold[j] == f)
        ix = np.searchsorted(test, i[mask])
        jx = np.searchsorted(test, j[mask])
        for offset in (1, 2):
            old = np.flatnonzero(fold == (f + offset) % 3)
            new = np.flatnonzero(fold == (f + 3 - offset) % 3)
            eligible = new[d["count"][new] == 4]
            prior = krr(gram, old, np.arange(n), q[old])
            for _ in range(repeats):
                g = rng.choice(eligible, 32, replace=False)
                big = np.r_[g, rng.choice(np.setdiff1d(new, g), 64, replace=False)]
                # q is an exact empirical proportion. This draw samples one of the
                # real binary clicks among the available query respondents uniformly.
                user = (rng.random((96, roles)) < q[big]).astype(float)
                left = np.column_stack([q[old]] * 4)
                right = np.column_stack(
                    [prior[g], user[:32], q[g], np.roll(user[:32], 1, axis=0)]
                )
                three = krr(gram, np.r_[old, g], test, np.vstack([left, right]))
                many = krr(gram, np.r_[old, big], test, np.vstack([q[old], user]))
                preds = [prior[test], *np.split(three, 4, axis=-1), many]
                for method, pred in zip(methods, preds):
                    losses[method][test] += ((pred - z[test]) ** 2).mean(1) / (
                        2 * repeats
                    )
                    a = higher(pred[ix], pred[jx])
                    utility_sum[method][mask] += utility(a, z[test], ix, jx) / (
                        2 * repeats
                    )
    return {
        k: {
            "brier": losses[k].mean(),
            "gain_vs_base": crossed(
                losses["base"] - losses[k], d["setups"], d["lists"]
            ),
            "gain_vs_pseudo": ci(losses["self32"] - losses[k], d["setups"]),
            "choice": policy(utility_sum["base"], utility_sum[k], d, i, block),
        }
        for k in methods
    }


def audit(d, score, fold, actor):
    n = len(fold)
    ix = np.arange(n)
    ok = (d["click"] == d["labels"][:, None]).sum(1) / d["count"]
    human = d["click"] == d["labels"][:, None]
    objs = d["mask"].sum(1)
    spacing = np.array([int(m["Proximity"]) for m in d["meta"]])
    pred = score[fold, ix].argmax(1) == d["labels"]
    sep = score[np.where(actor, 6, 7), ix].argmax(1) == d["labels"]
    spec = d["models"]["gazelle_dinov2_vitl14"][ix, d["labels"]]
    tests = {}
    for k, mask in [
        ("all", np.ones(n, bool)),
        ("two_far", (objs == 2) & (spacing == 3)),
        ("front", np.array([m["Angle"] == "front" for m in d["meta"]])),
        ("two", objs == 2),
        ("three", objs == 3),
        ("four", objs == 4),
    ]:
        rt = d["time"][mask]
        tests[k] = {
            "items": int(mask.sum()),
            "clicks": int(d["count"][mask].sum()),
            "human": ok[mask].mean(),
            "click_weighted": np.sum(human[mask]) / d["count"][mask].sum(),
            "median_rt": np.nanmedian(rt),
            "specialist": spec[mask].mean(),
            "adapted": pred[mask].mean(),
            "cross_actor": sep[mask].mean(),
            "human_advantage_pp": crossed(
                100 * (ok[mask] - pred[mask]), d["setups"][mask], d["lists"][mask]
            ),
        }
    ids = np.array([np.where(d["ids"] == j)[0][0] for j in d["first"].values()])
    people = np.array(list(d["first"]))
    col = (d["who"][ids] == people[:, None]).argmax(1)
    tests["first"] = {
        "n": len(ids),
        "correct": int(human[ids, col].sum()),
        "median_rt": float(np.median(d["time"][ids, col])),
        "solver": int(pred[ids].sum()),
    }
    return tests


def run():
    d = load()
    fold, actor, control, score = predictions(d)
    X = [inputs(d, fold, k, score, control) for k in range(3)]
    z, q = roles(d)
    n = d["count"]
    pred, wt = learn(fold, X, q, n)
    pair = pairs(d)
    out = {"recognition": audit(d, score, fold, actor), "same_image": {}}
    for model, p in pred.items():
        variants = {
            "one": (1, n >= 2),
            "one_matched": (1, n == 4),
            "three": (3, n == 4),
        }
        out["same_image"][model] = {
            k: result(d, pair, z, q, p, wt[model], num, m)
            for k, (num, m) in variants.items()
        }
    matched = pairs(d, same=True)
    out["same_view"] = {
        k: result(d, matched, z, q, pred["adapted"], wt["adapted"], num, m)["choice"]
        for k, (num, m) in variants.items()
    }
    out["transfer"] = transfer(d, pair, fold, X, z, q)
    return out


if __name__ == "__main__":
    scores = run()
    (ROOT / "results.json").write_text(json.dumps(scores, indent=2))
    print(ROOT / "results.json")
