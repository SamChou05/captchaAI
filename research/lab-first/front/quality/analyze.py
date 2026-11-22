"""Does one real comparison help pick a mesh preferred in independent comparisons?"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import HERE, ROOT, I, J, features, margins, pack, ratings, targets


def support(counts, k):
    a = counts[..., 0, None]
    n = counts.sum(-1, keepdims=True)
    j = np.arange(k + 1)
    p = hypergeom.pmf(j, n, a, k)
    assert np.allclose(p.sum(-1), 1)
    extra = np.broadcast_to(2 * j / max(k, 1) - 1, p.shape)
    # Expected signed choice of a remaining uniformly drawn held-out voter.
    y = (2 * (a - j) / (n - k) - 1).clip(-1, 1)
    return p, extra, y


def ridge(x, y, w, penalty=12):
    x = x.reshape(-1, x.shape[-1])
    y = y.reshape(-1)
    w = w.reshape(-1)
    scale = np.sqrt(np.average(x * x, weights=w, axis=0)).clip(0.001)
    z = x / scale
    wt = z.T * w
    return np.linalg.solve(wt @ z + penalty * np.eye(x.shape[-1]), wt @ y) / scale


def predict(x, y, p, fold, penalty=12):
    out = np.empty_like(y)
    for f in np.unique(fold):
        train = fold != f
        coef = ridge(x[train], y[train], p[train], penalty)
        out[~train] = x[~train] @ coef
    return out


def predictions(x, c, fold, utility):
    methods = {}
    base = c[..., 0] / c.sum(-1) * 2 - 1
    y = base if utility is None else margins(utility)
    for k, v in x.items():
        raw = predict(v, y, np.ones_like(y), fold)
        methods[k] = (raw[..., None], np.ones_like(y[..., None]), y[..., None])
        if v.shape[-1] == 1:
            methods["raw_" + k] = (v, np.ones_like(y[..., None]), y[..., None])
    methods["random"] = (
        np.zeros_like(y[..., None]),
        np.ones_like(y[..., None]),
        y[..., None],
    )
    model = x["automatic"]
    for k in (1, 3):
        prob, signal, remaining = support(c, k)
        truth = (
            remaining if utility is None else np.broadcast_to(y[..., None], prob.shape)
        )
        arr = np.repeat(model[:, :, None, :], k + 1, axis=2)
        arr = np.concatenate([arr, signal[..., None]], axis=-1)
        guess = predict(arr, truth, prob, fold)
        methods["with_" + str(k)] = (guess, prob, truth)
        methods["person_" + str(k)] = (signal, prob, truth)
        if k == 1:
            # Substitute a random vote from a different training object of
            # the same model pair at inference with the same fitted weights.
            dist = np.empty_like(prob)
            for f in np.unique(fold):
                dist[fold == f] = prob[fold != f].mean(0)
            methods["other_object"] = (
                guess,
                dist,
                np.broadcast_to(y[..., None], prob.shape),
            )
    return methods


def nested(x, c, fold, utility, *, distilled=False):
    """Select automated predictors via inner grouped CV before adding a vote."""
    target = 2 * c[..., 0] / c.sum(-1) - 1 if utility is None else margins(utility)
    weight = np.ones_like(target)
    methods = {
        "automatic": (
            np.zeros_like(target[..., None]),
            weight[..., None],
            target[..., None],
        )
    }
    for k in (1, 3):
        prob, signal, remaining = support(c, k)
        truth = (
            remaining
            if utility is None
            else np.broadcast_to(target[..., None], prob.shape)
        )
        methods["with_" + str(k)] = (np.empty_like(truth), prob, truth)
        methods["person_" + str(k)] = (signal, prob, truth)
    base = methods["automatic"][0]
    for f in np.unique(fold):
        train = fold != f
        use = {}
        fields = [
            "codex",
            "generator",
            "dino",
            "vlms",
            "automatic",
            "expanded",
            "video",
            "consensus",
            "consensus3",
        ]
        response = x["consensus3"][..., 0] if distilled else target
        for name in ["automatic"] if distilled else fields:
            for penalty in [48] if distilled else [12, 120, 1200]:
                pred = predict(
                    x[name][train], response[train], weight[train], fold[train], penalty
                )
                use[name, penalty] = margins(ratings(pred))
        choice = min(use, key=lambda key: np.mean((use[key] - target[train]) ** 2))
        name, p = choice
        estimate = np.empty_like(target)
        estimate[train] = use[choice]
        coef = ridge(x[name][train], response[train], weight[train], p)
        estimate[~train] = margins(ratings(x[name][~train] @ coef))
        base[~train, :, 0] = estimate[~train]
        for k in (1, 3):
            forecast, prob, truth = methods["with_" + str(k)]
            signal = methods["person_" + str(k)][0]
            combined = np.stack(
                [np.broadcast_to(estimate[..., None], prob.shape), signal], axis=-1
            )
            vote_coef = ridge(combined[train], truth[train], prob[train])
            forecast[~train] = combined[~train] @ vote_coef
    forecast, prob, truth = methods["with_1"]
    dist = np.empty_like(prob)
    for f in np.unique(fold):
        dist[fold == f] = prob[fold != f].mean(0)
    methods["other_object"] = (
        forecast,
        dist,
        np.broadcast_to(target[..., None], prob.shape),
    )
    return methods


def summarize(objects, cat):
    names = list(objects)
    values = np.stack(list(objects.values()), axis=1)
    _, ids = np.unique(cat, return_inverse=True)
    n = ids.max() + 1
    rng = np.random.default_rng(48636)
    w = rng.multinomial(n, np.ones(n) / n, size=5000)[:, ids]
    mu = (w @ values) / w.sum(1)[:, None]
    diff = mu - mu[:, names.index("automatic") : names.index("automatic") + 1]
    low, high = np.quantile(diff, [0.025, 0.975], axis=0)
    means = values.mean(0)
    return {
        name: {
            "value": means[j],
            "diff": means[j] - means[names.index("automatic")],
            "low": low[j],
            "high": high[j],
        }
        for j, name in enumerate(names)
    }


def score(x, c, cat, fold, utility, fit=predictions):
    ps = fit(x, c, fold, utility)
    initial = ps["automatic"][0][..., 0]
    strength = ratings(initial)
    two = np.argsort(-strength, axis=1)[:, :2]
    ia = two.min(-1)
    ib = two.max(-1)
    chosen = (I[None] == ia[:, None]) & (J[None] == ib[:, None])
    assert chosen.sum() == len(c)
    main = {}
    final = {}
    related = {}
    error = {}
    others = {}
    target = 0.5 if utility is None else (utility[:, I] + utility[:, J]) / 2
    for m, (v, p, y) in ps.items():
        raw = (np.sign(v) * p * y).sum(-1)
        val = target + 0.5 * raw
        main[m] = val.mean(1)
        final[m] = val[chosen]
        related[m] = val[:, (I == 1) & (J == 2)].ravel()
        others[m] = val[:, ~((I == 1) & (J == 2))].mean(1)
        if utility is not None:
            error[m] = ((v - y) ** 2 * p).sum(-1).mean(1)
        else:
            t = (y + 1) / 2
            pr = (np.clip(v, -1, 1) + 1) / 2
            error[m] = ((pr**2 - 2 * pr * t + t) * p).sum(-1).mean(1)
    if utility is not None:
        final["direct_pick_four"] = utility[np.arange(len(c)), two[:, 0]]
        final["observed_oracle"] = utility.max(1)
        main["observed_oracle"] = np.maximum(utility[:, I], utility[:, J]).mean(1)
    return {
        s: summarize(d, cat)
        for s, d in [
            ("all", main),
            ("top_two", final),
            ("meshy_versions", related),
            ("across_families", others),
            ("error", error),
        ]
    }


def tournament(x, c, cat, fold, utility, *, distilled=False):
    """Use the same three-vote budget across a knockout bracket or on one final."""
    ps = nested(x, c, fold, utility, distilled=distilled)
    order = np.argsort(-ratings(ps["automatic"][0][..., 0]), axis=-1)
    row = np.arange(len(c))
    out = {}
    for name, (pred, p, _) in ps.items():
        odds = np.zeros((len(c), 4, 4))
        chosen = 0.5 + 0.5 * (p * np.sign(pred)).sum(-1)
        odds[:, I, J] = chosen
        odds[:, J, I] = 1 - chosen
        a, b = order[:, 0], order[:, 1]
        win = odds[row, a, b]
        out[name] = win * utility[row, a] + (1 - win) * utility[row, b]
        # Evaluate one vote per match in a seeded bracket with two semifinals.
        if name not in ("with_1", "person_1"):
            continue
        s, t = order[:, [0, 3]].T, order[:, [1, 2]].T
        p1 = odds[row, s[0], s[1]]
        p2 = odds[row, t[0], t[1]]
        val = np.zeros(len(c))
        for a, p_a in zip(s, (p1, 1 - p1), strict=True):
            for b, p_b in zip(t, (p2, 1 - p2), strict=True):
                w = odds[row, a, b]
                val += p_a * p_b * (w * utility[row, a] + (1 - w) * utility[row, b])
        out["bracket_" + name] = val
    out["codex"] = utility[row, ratings(x["codex"][..., 0]).argmax(-1)]
    out["video"] = utility[row, ratings(x["video"][..., 0]).argmax(-1)]
    return summarize(out, cat), summarize(dict(out, automatic=out["codex"]), cat)


def run(path):
    x = features(path)
    c, u, v, cat, fold, extra = targets()
    extra.update(
        categories=len(set(cat)),
        fold_sizes=np.bincount(fold).tolist(),
        mean_opponent_wins=u.mean(0).tolist(),
    )
    result = {"audit": extra}
    for key, outcome in [("opponents", u), ("strong_opponents", v), ("peer", None)]:
        result[key] = score(x, c, cat, fold, outcome)
        result["nested_" + key] = score(x, c, cat, fold, outcome, fit=nested)
    result["tournament"], result["tournament_vs_codex"] = tournament(x, c, cat, fold, u)
    result["distilled"], _ = tournament(x, c, cat, fold, u, distilled=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    path = HERE / "scores.npz"
    if args.rebuild:
        path = ROOT / "rebuilt.npz"
        pack(path)
    result = run(path)
    (ROOT / "results.json").write_text(json.dumps(result, indent=2))
    for t in ["opponents", "peer"]:
        print(t, {k: round(v["value"], 4) for k, v in result[t]["all"].items()})
