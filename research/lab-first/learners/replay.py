"""Replay small pilot samples on new words against independent respondents."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.linalg import solve

from inputs import ROOT, load

COUNTS = (1, 2, 3, 20)
DRAWS = 384


def zscore(a):
    return (a - a.mean(0)) / a.std(0).clip(1e-8)


def actual(y):
    rest = y.sum(1, keepdims=True) - y
    return np.stack([y.mean(0), (zscore(y) * zscore(rest)).mean(0)], axis=-1)


def predict(x, train, test, labels):
    # Center and scale using training words. A Gaussian plus linear kernel
    # allows both smooth nonlinear effects and extrapolation on word norms.
    mu = np.nanmean(x[train], axis=0)
    x = np.nan_to_num(x - mu)
    scale = x[train].std(0)
    x = x[:, scale > 1e-7] / scale[scale > 1e-7]
    x = x.clip(-4, 4)
    gram = x @ x.T / x.shape[1]
    dist = np.diag(gram)[:, None] + np.diag(gram)[None, :] - 2 * gram
    k = gram + np.exp(-0.5 * dist)
    prior = labels.mean(0)
    coeff = solve(
        k[np.ix_(train, train)] + 1.0 * np.eye(len(train)),
        labels - prior,
        assume_a="pos",
    )
    value = k[np.ix_(test, train)] @ coeff + prior
    return value.clip([0.001, -1], [0.999, 1])


def prior(x, ys, train, test):
    labels = actual(ys[:, train])
    return {k: predict(feat, train, test, labels) for k, feat in x.items()}


def fit_priors(x, fit, folds, train, test):
    options = prior(x, fit, train, test)
    validation = {k: np.zeros((len(train), 2)) for k in options}
    for g in np.unique(folds[train]):
        keep = folds[train] != g
        predicted = prior(x, fit, train[keep], train[~keep])
        for k, xhat in predicted.items():
            validation[k][~keep] = xhat
    yt = actual(fit[:, train])
    # Select features independently for probability and discrimination
    # using errors on historical items only.
    keys = list(options)
    cv = np.array([np.mean((validation[k] - yt) ** 2, 0) for k in keys])
    best = [keys[j] for j in np.argmin(cv, axis=0)]
    for items in (options, validation):
        items["selected"] = np.column_stack(
            [items[k][:, j] for j, k in enumerate(best)]
        )
    return options, validation, yt, best


def signal(q, z, base):
    p, r = base.T
    sd = np.sqrt(p * (1 - p))
    term = q - p
    return np.stack([term, term * (p - 0.65), z * term - r * sd, z * r * sd], axis=-1)


def posterior_weight(h, delta, k):
    # Ridge residual regression integrating over k distinct query respondents.
    n, _, nf = h.shape
    avg = h.mean(0)
    gram = avg.T @ avg
    flat = (h - avg).reshape(-1, nf)
    gram += flat.T @ flat * (n - k) / (n - 1) / k / n
    penalty = 0.03 * np.maximum(np.diag(gram), 1e-8)
    return solve(gram + np.diag(penalty), avg.T @ delta, assume_a="pos")


def simulate(xs, fit, query, folds, pairs, rng):
    blocks = {}
    idx = []
    groups = []
    winners = []
    for block, (train, test) in enumerate(pairs):
        assert len(set(train) & set(test)) == 0
        options, validation, y, best = fit_priors(xs, fit, folds, train, test)
        winners.append(best)
        values = {k: p[None, :, :] for k, p in options.items()}
        scores = query[:, train].sum(1, keepdims=True)
        z = zscore(scores)
        ztrain = zscore(scores - query[:, train])
        q = query[:, test]
        # Independent draws per item. Reuse the same respondents across dose comparisons.
        index = np.broadcast_to(
            np.arange(len(q), dtype="int16"), (DRAWS, len(test), len(q))
        )
        take = rng.permuted(index, axis=-1)[:, :, : max(COUNTS)]
        for base in ["selected", "codex"]:
            p = options[base]
            htrain = signal(query[:, train], ztrain, validation[base])
            htest = signal(q, z, p)
            sampled = htest[take, np.arange(len(test))[None, :, None]]
            for count in COUNTS:
                h = sampled[:, :, :count].mean(2)
                for name, width in [("click", 2), ("known", 4)]:
                    w = posterior_weight(
                        htrain[:, :, :width], y - validation[base], count
                    )
                    updated = p + h[:, :, :width] @ w
                    values[f"{base}_{name}{count}"] = updated.clip(
                        [0.001, -1], [0.999, 1]
                    )
        for k, v in values.items():
            blocks.setdefault(k, []).append(v)
        idx.extend(test)
        groups.extend([block] * len(test))
    return (
        np.array(idx),
        np.array(groups),
        {k: np.concatenate(v, axis=1) for k, v in blocks.items()},
        winners,
    )


def selected(p, groups, hard=False):
    # Exact quota of 10/40 in each fold, or 12/50 in the independent replication.
    out = np.zeros_like(p, dtype=bool)
    for g in np.unique(groups):
        ids = np.flatnonzero(groups == g)
        k = (3 * len(ids)) // 5 if hard else len(ids) // 4
        indices = np.argpartition(p[:, ids], len(ids) - k, axis=1)[:, -k:]
        np.put_along_axis(out, ids[indices], True, axis=-1)
    return out


def alpha(y, mask):
    k = mask.sum(-1)
    total = y @ mask.T.astype(float)
    return (k / (k - 1) * (1 - (mask @ y.var(0)) / total.var(0))).mean()


def report(truth, forecast, groups):
    target = actual(truth)
    p, r = target.T
    stats = {}
    for name, model in forecast.items():
        base = name.partition("_")[0]
        kept = selected(forecast[base][:, :, 1], groups)
        pp = model[:, :, 0]
        est_r = model[:, :, 1]
        mse = np.mean((pp - p) ** 2)
        choose = selected(est_r, groups)
        n = choose[0].sum()
        hardest = selected(-pp, groups, True)
        stats[name] = {
            "hardest_rate": np.mean(hardest @ p / hardest[0].sum()),
            "brier": mse + np.mean(p * (1 - p)),
            "rmse": np.sqrt(mse),
            "r_rmse": np.sqrt(np.mean((est_r - r) ** 2)),
            "selected_r": np.mean(choose @ r / n),
            "alpha": alpha(truth, choose),
            "changed": np.mean((choose & ~kept).sum(1)),
            "rate": choose.mean(axis=0) @ p / n,
        }
    return stats


def interval(replays, seed, boot, same_cohort):
    compare = [
        "selected_click1",
        "selected_click2",
        "selected_click3",
        "selected_known3",
        "selected_click20",
        "selected_known20",
        "codex_click1",
        "codex_click3",
    ]
    rng = np.random.default_rng(seed)
    out = np.zeros((boot, len(compare), 3))
    # Resample the same words across participant rotations, and reference
    # people independently within rotation. Future cohort is shared.
    grp = replays[0][1]
    groupids = [np.flatnonzero(grp == k) for k in np.unique(grp)]
    prepared = []
    for y, g, pred in replays:
        keys = ["selected", "codex"] + compare
        baseline = np.asarray([int(k.startswith("codex")) for k in compare])
        prob = np.array([pred[k][:, :, 0].mean(0) for k in keys])
        sq = np.array([np.square(pred[k][:, :, 0]).mean(0) for k in keys])
        prepared.append((y, pred, prob, sq))
    for b in range(boot):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in groupids])
        take = rng.integers(DRAWS, size=48)
        for who, (y, pred, prob, sq) in enumerate(prepared):
            if who == 0 or not same_cohort:
                people = rng.integers(len(y), size=len(y))
            p, r = actual(y[people]).T
            risk = (sq - 2 * prob * p)[:, idx].mean(axis=-1)
            out[b, :, 0] += (risk[baseline] - risk[2:]) / len(replays)
            for metric, (which, quality, hard) in enumerate(
                [(1, r, False), (0, -p, True)], 1
            ):
                values = []
                for k in keys:
                    v = pred[k]
                    order = v[take if len(v) > 1 else [0], :, which][:, idx]
                    mask = selected(-order if hard else order, grp, hard)
                    values.append(np.mean(mask @ quality[idx] / mask[0].sum()))
                values = np.array(values)
                out[b, :, metric] += (values[2:] - values[baseline]) / len(replays)
    return {
        k: np.quantile(out[:, j, :], [0.025, 0.975], axis=0).T.tolist()
        for j, k in enumerate(compare)
    }


def experiment(d, future=False, seed=3842, boot=600):
    y = d["y"]
    rng = np.random.default_rng(seed)
    n = 3 if not future else 2
    pool = rng.permutation(len(y)) % n
    all_words = np.arange(y.shape[1])
    folds = rng.permutation(len(all_words)) % 5
    if future:
        roster = d["roster"]
        pairs = [(np.setdiff1d(all_words, roster), roster)]
    else:
        pairs = [(all_words[folds != i], all_words[folds == i]) for i in range(5)]
    results = []
    replays = []
    choices = []
    for i in range(n):
        train = y[pool == i]
        query = y[pool == (i + 1) % n]
        idx, groups, fs, winners = simulate(d["x"], train, query, folds, pairs, rng)
        truth = d["y5"] if future else y[pool == (i + 2) % n][:, idx]
        assert truth.shape[1] == len(idx)
        results.append(report(truth, fs, groups))
        choices.extend(winners)
        replays.append((truth, groups, fs))
    metrics = {
        name: {lab: np.mean([v[name][lab] for v in results]) for lab in metrics}
        for name, metrics in results[0].items()
    }
    ci = interval(replays, seed + 1, boot, future) if boot else {}
    return {"metrics": metrics, "intervals": ci, "models_selected": choices}


def audit(d):
    y = d["y"]
    cols = d["roster"]
    future = d["y5"]
    roster = y[:, cols]
    raw = actual(y)
    ids = np.argsort(raw[:, 1])[-50:]
    mask = np.ones((1, 50), bool)
    easy = raw[:, 0] >= 0.9
    return {
        "n_easy": int(easy.sum()),
        "p_easy": y[:, easy].mean(),
        "solve_easy": {k: v[easy, 3].mean() for k, v in d["teachers"].items()},
        "n_people": len(y),
        "n_items": y.shape[1],
        "p": y.mean(),
        "roster4": roster.mean(),
        "roster5": future.mean(),
        "r_overlaps": len(set(cols) & set(ids)),
        "alpha4": alpha(roster, mask),
        "alpha5": alpha(future, mask),
        "test_retest_p": np.corrcoef(roster.mean(0), future.mean(0))[0, 1],
        "test_retest_r": np.corrcoef(actual(roster)[:, 1], actual(future)[:, 1])[0, 1],
        "teachers": {
            k: {
                "solve": v[:, 3].mean(),
                "p_corr": np.corrcoef(raw[:, 0], v[:, 2])[0, 1],
                "r_corr": np.corrcoef(raw[:, 1], v[:, 1] - v[:, 0])[0, 1],
            }
            for k, v in d["teachers"].items()
        },
    }


if __name__ == "__main__":
    import json

    d = load()
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    results = {
        "audit": audit(d),
        "study4": experiment(d, boot=reps),
        "study5": experiment(d, True, boot=reps),
    }
    path = ROOT / "results.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(path)
