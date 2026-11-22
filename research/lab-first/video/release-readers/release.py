"""Choose one video generator on pilot prompts; evaluate its support on held-out prompts."""

import csv
import gzip
import itertools
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MEASURES = ("vq", "mq", "ta", "qwen", "full", "short")
REPEATS = 10
REFERENCE = ("per_prompt", "calibrated_vq", "vq_blend")
BUDGETS = (1, 4, 16, 64, 256)


def load(folder=HERE):
    path = folder.parent / "scores.csv.gz"
    with gzip.open(path, "rt") as f:
        rows = list(csv.DictReader(f))
    with (folder / "rankings.csv").open() as f:
        ranks = {(r["arm"], r["clip"]): float(r["rank"]) for r in csv.DictReader(f)}
    models = sorted({r[k] for r in rows for k in ("model1", "model2")})
    matches = np.array(list(itertools.combinations(range(len(models)), 2)))
    lookup = {tuple(pair): i for i, pair in enumerate(matches)}
    scenes = sorted({r["scene"] for r in rows})
    group_for_scene = np.array(
        [next(r["prompt_group"] for r in rows if r["scene"] == s) for s in scenes]
    )
    bundles = [np.flatnonzero(group_for_scene == g) for g in np.unique(group_for_scene)]
    counts = np.zeros((len(matches), len(scenes)), int)
    wins = counts.copy()
    x = np.zeros((*counts.shape, len(MEASURES)))
    for r in rows:
        pair = [models.index(r[k]) for k in ("model1", "model2")]
        sign = 1 if pair[0] < pair[1] else -1
        idx = (lookup[tuple(sorted(pair))], scenes.index(r["scene"]))
        assert counts[idx] == 0
        n, a = int(r["n"]), int(r["wins1"])
        counts[idx] = n
        wins[idx] = a if sign == 1 else n - a
        raw = [float(r[k]) for k in MEASURES[:4]]
        raw.extend(
            ranks[arm, r["clip2"]] - ranks[arm, r["clip1"]] for arm in MEASURES[4:]
        )
        x[idx] = sign * np.array(raw)
    assert counts.shape == (66, 25) and counts.min() >= 35 and counts.sum() == 128921
    assert len(bundles) == 24 and max(map(len, bundles)) == 2

    def group(a):
        return np.stack([a[:, i].mean(axis=1) for i in bundles], axis=1)

    return (
        models,
        matches,
        group(wins / counts),
        group(x),
        group(np.sign(x)),
        wins,
        counts,
        bundles,
    )


def distribution(p, limit=16):
    """Distribution of success counts from k distinct, uniformly sampled prompt groups."""
    assert p.shape[1] >= limit
    dp = np.zeros((len(p), limit + 1, limit + 1))
    dp[:, 0, 0] = 1
    for count, vote in enumerate(p.T, 1):
        k = min(count, limit)
        included = (np.arange(1, k + 1) / count)[None, :, None]
        win = vote[:, None, None]
        prev = dp[:, :k].copy()
        dp[:, 1 : k + 1] *= 1 - included
        dp[:, 1 : k + 1] += included * (1 - win) * prev
        dp[:, 1 : k + 1, 1:] += included * win * prev[:, :, :-1]
    assert np.allclose(dp.sum(2), 1)
    assert np.allclose(
        dp @ np.arange(limit + 1), p.mean(1)[:, None] * np.arange(limit + 1)
    )
    return {
        k: (np.arange(k + 1)[None, :] / k, dp[:, k, : k + 1])
        for k in BUDGETS
        if k <= limit
    }


def repeated_panel(wins, counts, bundles, pilot, budget, rng):
    """Even allocation over prompt groups, then stills, without replacement among votes."""
    total = 256
    each, extra = divmod(budget, pilot.sum())
    order = rng.random((total, pilot.sum())).argsort(-1)
    allotment = each + (order < extra)
    take = np.zeros((total, wins.shape[1]), int)
    for col, i in enumerate(np.flatnonzero(pilot)):
        idx = bundles[i]
        m = allotment[:, col]
        if len(idx) == 1:
            take[:, idx[0]] = m
        else:
            left = m // 2 + (m % 2) * rng.integers(0, 2, size=total)
            take[:, idx[0]] = left
            take[:, idx[1]] = m - left
    assert (take.sum(1) == budget).all()
    draws = rng.hypergeometric(
        wins[:, None, :], (counts - wins)[:, None, :], take[None, :, :]
    )
    return draws.sum(-1) / budget, 1 / total


def ridge(x, y, history):
    """No intercept after centering targets at 0.5. Each row of history marks permitted matches."""
    # Compute sum of cross-products by historical matchup for batched fitting.
    gram = np.einsum("mgi,mgj->mij", x, x)
    target = np.einsum("mgi,mg->mi", x, y - 0.5)
    lhs = np.einsum("mn,nij->mij", history, gram)
    # Equivalent to RMS scaling on training set, then L2 penalty 8.
    scale2 = np.diagonal(lhs, axis1=1, axis2=2) / (x.shape[1] * history.sum(1)[:, None])
    penalty = 8 * np.maximum(scale2, 1e-14)
    lhs += np.eye(x.shape[-1])[None, :, :] * penalty[:, :, None]
    coef = np.linalg.solve(lhs, (history @ target)[:, :, None])[:, :, 0]
    return np.clip(0.5 + np.einsum("mgi,mi->mg", x, coef), 0, 1).mean(1)


def predictors(matches, x, z, y, known):
    """Calibrate on other matchups. x gives margins, z gives signed wins, y gives vote shares."""
    identity = np.eye(matches.max() + 1)
    identity = (identity[matches[:, 0]] - identity[matches[:, 1]])[:, None, :]
    if known:
        history = ~np.eye(len(matches), dtype=bool)
    else:
        present = np.abs(identity[:, 0])
        history = (present @ present.T) == 0
    n = len(np.unique(matches))
    assert np.all(
        history.sum(1) == (len(matches) - 1 if known else (n - 2) * (n - 3) // 2)
    )
    assert not history.diagonal().any()

    def design(features):
        if known:
            return np.concatenate(
                [features, np.repeat(identity, features.shape[1], axis=1)], 2
            )
        return features

    avg = y.mean(1, keepdims=True)
    signed = z.mean(1, keepdims=True)
    raw = x.mean(1, keepdims=True)
    fitted = {
        "per_prompt": ridge(design(x), y, history),
        "aggregate": ridge(design(signed), avg, history),
        "aggregate_raw": ridge(design(raw), avg, history),
        "combined_vq": ridge(
            design(np.concatenate([signed[:, :, :1], raw[:, :, :1]], axis=2)),
            avg,
            history,
        ),
        "calibrated_vq": ridge(signed[:, :, :1], avg, history),
        "calibrated_mean_vq": ridge(raw[:, :, :1], avg, history),
    }
    if known:
        fitted["identity"] = ridge(identity, avg, history)
    anchor = fitted["per_prompt"] if known else fitted["calibrated_mean_vq"]
    fitted["vq_blend"] = 0.8 * anchor + 0.2 * (0.5 + 0.5 * signed[:, 0, 0])
    return fitted


def record(results, future, heldout, target, method, estimate, mass=1):
    # One release choice per matchup across all its future prompts.
    decision = np.sum(mass * np.sign(estimate - 0.5), axis=1, keepdims=True)
    support, majority, loss = results[method]
    support[:, future] += (0.5 + decision * (heldout - 0.5)) / REPEATS
    majority[:, future] += (0.5 + 0.5 * decision * np.sign(target - 0.5)) / REPEATS
    loss[:, future] += (
        np.sum(mass * (estimate - target) ** 2, axis=1, keepdims=True) / REPEATS
    )


def outcomes(dataset, first_seed=1849, omissions=None):
    _, matches, y, x, z, wins, counts, bundles = dataset
    # Refit on a reduced bank when assessing sensitivity to a prompt or system.
    prompt, system = omissions or (-1, -1)
    keep = np.arange(y.shape[1]) != prompt
    retain_matches = ~(matches == system).any(axis=1)
    matches, y, x, z = (v[retain_matches] for v in (matches, y, x, z))
    outputs = {
        mode: defaultdict(lambda: np.zeros((3, *y.shape)))
        for mode in ("unseen", "known")
    }
    for seed in range(first_seed, first_seed + REPEATS):
        rng = np.random.default_rng(seed)
        folds = np.empty(y.shape[1], int)
        folds[rng.permutation(len(folds))] = np.arange(len(folds)) % 5
        for fold in range(5):
            pilot, future = keep & (folds != fold), keep & (folds == fold)
            target = y[:, future].mean(1, keepdims=True)
            panels = distribution(y[:, pilot])
            if omissions is None:
                for budget in (64, 256):
                    panels[budget] = repeated_panel(
                        wins, counts, bundles, pilot, budget, rng
                    )
                pseudo = {
                    name: distribution(0.5 + 0.5 * z[:, pilot, MEASURES.index(name)])[
                        16
                    ]
                    for name in ("vq", "full", "short")
                }
            for mode, results in outputs.items():
                add = partial(record, results, future, y[:, future], target)
                fitted = predictors(
                    matches, x[:, pilot], z[:, pilot], y[:, pilot], mode == "known"
                )
                prior_names = REFERENCE if omissions else fitted
                budgets = (16,) if omissions else BUDGETS
                for name in prior_names:
                    base = fitted[name][:, None]
                    add(name, base)
                    for k in budgets:
                        v, mass = panels[k]
                        add(f"{name}+human_{k}", base + k / (64 + k) * (v - base), mass)
                    if omissions is None:
                        v, mass = panels[16]
                        for weight in (0.05, 0.1, 0.4):
                            add(
                                f"{name}+weight_{weight}",
                                base + weight * (v - base),
                                mass,
                            )
                        for judge, (v, mass) in pseudo.items():
                            add(f"{name}+pseudo_{judge}", base + 0.2 * (v - base), mass)
                if omissions is None:
                    for i, name in enumerate(MEASURES):
                        add(
                            "vote_" + name,
                            0.5 + 0.5 * z[:, pilot, i].mean(1, keepdims=True),
                        )
                        add(
                            "mean_" + name,
                            0.5 + 0.5 * np.sign(x[:, pilot, i].mean(1, keepdims=True)),
                        )
                    add("hindsight", target)
                    add("all_pilot_votes", y[:, pilot].mean(1, keepdims=True))
                    for k, (v, mass) in panels.items():
                        add("human_" + str(k), v, mass)
    return {
        mode: {key: a[:, :, keep] for key, a in stats.items()}
        for mode, stats in outputs.items()
    }


def compare(left, right, draws):
    delta = 100 * (left - right)
    boot = delta.mean(0)[draws].mean(1)
    return [delta.mean(), *np.quantile(boot, [0.025, 0.975])]


def report(dataset, outputs):
    _, _, y, *_ = dataset
    draws = np.random.default_rng(602).integers(y.shape[1], size=(10000, y.shape[1]))
    result = {}
    for mode, entries in outputs.items():
        baseline = {
            k: a
            for k, a in entries.items()
            if ("+" not in k or "+pseudo_" in k)
            and k not in ("all_pilot_votes", "hindsight")
            and not k.startswith("human")
        }
        strongest = max(baseline, key=lambda k: baseline[k][0].mean())

        methods = {}
        for k, (support, majority, loss) in entries.items():
            values = {"support": support.mean(), "future_majority": majority.mean()}
            if not k.startswith(("mean_", "vote_")):
                values["share_rmse"] = np.sqrt(loss.mean())
            if "+human_" in k or k.startswith(("human_", "all_pilot")):
                values["vs_strongest_pp"] = compare(
                    support, entries[strongest][0], draws
                )
            if "+human_" in k:
                values["vs_own_prior_pp"] = compare(
                    support, entries[k.split("+")[0]][0], draws
                )
            methods[k] = values
        result[mode] = {"strongest": strongest, "methods": methods}
    return result


def family_example(dataset, outputs):
    """Illustrate the lone same-family comparison in this cohort."""
    models, matches, y, _, _, _, counts, _ = dataset
    names = ("minimax-h3", "minimax-h3-max")
    pair = [models.index(name) for name in names]
    (idx,) = np.flatnonzero((matches == pair).all(1))
    selected = ("vq_blend", "vq_blend+human_16", "human_16", "all_pilot_votes")
    return {
        "systems": names,
        "votes": int(counts[idx].sum()),
        "first_model_support": y[idx].mean(),
        "methods": {
            mode: {k: r[k][0, idx].mean() for k in selected}
            for mode, r in outputs.items()
        },
    }


def sensitivity(dataset, outputs):
    """Delete one prompt or system and refit, preserving all other fold assignments."""

    def deltas(out):
        return {
            f"{mode}_{k}": 100 * (s[k + "+human_16"][0] - s[k][0]).mean()
            for mode, s in out.items()
            for k in REFERENCE
        }

    central = deltas(outputs)
    alternate = deltas(outcomes(dataset, first_seed=29103, omissions=(-1, -1)))
    by_prompt = [deltas(outcomes(dataset, omissions=(i, -1))) for i in range(24)]
    by_system = [deltas(outcomes(dataset, omissions=(-1, i))) for i in range(12)]
    result = {}
    for key, value in central.items():
        record = {"delta_pp": value, "alternate_partition_delta_pp": alternate[key]}
        for name, cases in [("prompt", by_prompt), ("model", by_system)]:
            a = np.array([v[key] for v in cases])
            record[name + "_range_pp"] = [a.min(), a.max()]
            record[name + "_jackknife_se_pp"] = np.sqrt((len(a) - 1) * a.var())
        result[key] = record
    return result


if __name__ == "__main__":
    dataset = load()
    outputs = outcomes(dataset)
    results = report(dataset, outputs)
    results["family_example"] = family_example(dataset, outputs)
    results["sensitivity"] = sensitivity(dataset, outputs)
    (HERE / "release-results.json").write_text(json.dumps(results, indent=2) + "\n")
