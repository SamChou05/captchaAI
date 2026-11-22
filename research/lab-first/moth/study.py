"""Predict time to successful bird localization with fixed, equal response budgets."""

import json
import sys
from pathlib import Path

import numpy as np

SEED = 418
BUDGETS = [1, 3]
DRAWS = 512
REPEATS = 5
ARMS = [
    "auto",
    "status",
    "fast",
    "synthetic_fast",
    "full",
    "synthetic_full",
    "time",
    "direct",
]
ENDPOINTS = ["brier", "logtime_mse", "geomean_mae_seconds"]
DEADLINE = 3000


def cases():
    rows = list(map(json.loads, Path("items.jsonl").read_text().splitlines()))
    keys = list(rows[0]["features"])
    x = np.array([[r["features"][k] for k in keys] for r in rows])
    groups = np.array(
        [
            "qwen"
            if k.startswith("qwen")
            else "detector"
            if k.startswith("biref")
            else "photo"
            for k in keys
        ]
    )
    source = [np.array(r["ms"]) for r in rows]
    values = []
    for t in source:
        rt = np.log(t / DEADLINE)
        hit = t <= DEADLINE
        values.append(
            np.column_stack([hit, np.minimum(0, rt), np.maximum(0, rt), rt**2])
        )
    return x, groups, values


def draws(values, k):
    rng = np.random.default_rng(SEED)
    observed = []
    other = []
    for x in values:
        ix = np.argsort(rng.random((DRAWS, len(x))), axis=1)[:, :k]
        obs = x[ix].sum(1)
        observed.append(obs / k)
        other.append((x.sum(0) - obs) / (len(x) - k))
    return np.array(observed), np.array(other)


def outcomes(x):
    return np.stack([x[..., 0], x[..., 1] + x[..., 2]], axis=-1)


def design(x, group, name, train):
    mask = np.ones(len(group), bool) if name == "all" else (group == name)
    vals = x[:, mask]
    features = (vals - vals[train].mean(0)) / np.maximum(vals[train].std(0), 1e-9)
    return np.column_stack([np.ones(len(x)), features])


def prior(x, group, y, train, families):
    # Inner leave-one-photo-out error via the ridge hat diagonal, with
    # standardization from the outer training pool. Never use test outcomes.
    best = None
    alternatives = {}
    scale = np.maximum(outcomes(y[train]).std(axis=0), 0.01)
    for name in families:
        design_x = design(x, group, name, train)
        for alpha in [1] if name == "constant" else [3, 30, 300]:
            w = design_x[train]
            reg = np.diag([0] + [alpha] * (w.shape[1] - 1))
            inv = w.T @ w + reg
            proj = design_x @ np.linalg.solve(inv, w.T)
            pred = proj @ y[train]
            diagonal = np.diag(proj[train])[:, None]
            loo = (pred[train] - diagonal * y[train]) / (1 - diagonal)
            loss = np.mean(((outcomes(loo) - outcomes(y[train])) / scale) ** 2)
            if name not in alternatives or loss < alternatives[name][0]:
                alternatives[name] = (loss, outcomes(pred))
            if best is None or loss < best[0]:
                best = (loss, name, alpha, pred, loo, design_x, inv)
    return best, {k: v for k, (_, v) in alternatives.items()}


def extra(obs, prior, method):
    # Every update sees the same selected records. "status" is the derived
    # 3-second bit. Exact study pass status is always one.
    residual = obs[:, :, :3] - prior[:, None, :3]
    bit, fast, slow = residual.transpose(2, 0, 1)
    if method == "status":
        return bit[..., None]
    if method == "time":
        return (fast + slow)[..., None]
    if method.startswith("synthetic"):
        # Keep the exact observed fast/slow labels, replace conditional latencies
        # with their predicted conditional means. No Monte Carlo variance penalty.
        p = prior[:, 0].clip(0.02, 0.98)
        f = np.clip(prior[:, 1] / p, -2, 0)
        s = np.clip(prior[:, 2] / (1 - p), 0, 2.4)
        fast = obs[..., 0] * f[:, None] - prior[:, None, 1]
        slow = (1 - obs[..., 0]) * s[:, None] - prior[:, None, 2]
    if method in ("fast", "synthetic_fast"):
        return np.stack([bit, fast], axis=-1)
    return np.stack([bit, fast, slow], axis=-1)


def updates(arm, obs, other, train, use, prior_all, loo):
    d = extra(obs[train], loo, arm).reshape(len(train) * DRAWS, -1)
    y = (outcomes(other[train]) - outcomes(loo)[:, None, :]).reshape(-1, 2)
    penalty = 0.001 * len(d) * np.eye(d.shape[1])
    beta = np.linalg.solve(d.T @ d + penalty, d.T @ y)
    return extra(obs[use], prior_all[use], arm) @ beta


def batch_loss(pred, truth):
    b, t = pred.transpose(2, 0, 1)
    b = np.clip(b, 0, 1)
    y = truth[:, :, 0]
    z = truth[:, :, 1] + truth[:, :, 2]
    err = np.stack(
        [
            b * b - 2 * b * y + y,
            t * t - 2 * t * z + truth[:, :, 3],
            (DEADLINE / 1000) * np.abs(np.exp(t) - np.exp(z)),
        ],
        axis=-1,
    ).mean(1)
    # Pick two of seven or eight birds per test batch for longer review.
    # Integrate uniform tie-breaking rather than using case order for constant predictors.
    second = np.partition(b, 1, axis=0)[1]
    strict = b < second
    tied = b == second
    weight = strict + tied * (2 - strict.sum(0)) / tied.sum(0)
    hard = np.mean((weight * (1 - y)).sum(0) / 2)
    return err, hard, weight


def evaluate(mode, x, group, y, obs, other, families):
    all_arms = [*ARMS, *families] if len(families) > 1 else ARMS
    losses = {k: np.zeros((len(y), 3)) for k in all_arms}
    selected = {k: [] for k in all_arms}
    changes = {k: [] for k in all_arms}
    models = []
    for repeat in range(REPEATS):
        indices = np.random.default_rng(SEED + repeat).permutation(len(y))
        folds = np.array_split(indices, 5)
        for i, test in enumerate(folds):
            use = folds[(i + 1) % 5] if mode == "transfer" else test
            train = np.setdiff1d(indices, np.union1d(test, use))
            best, alternatives = prior(x, group, y, train, families)
            _, family, alpha, pred, loo, design_x, inv = best
            models.append(f"{family}:{alpha}")
            base = outcomes(pred[test])[:, None, :]
            truth = y[test, None, :] if mode == "transfer" else other[test]
            if mode == "transfer":
                # Append pseudo-targets for the adaptation photos. The model-only
                # pseudo-target equals its fitted prediction. The common ridge design,
                # penalty and source labels are frozen. Updated pseudo-targets use k
                # actual observations each. Formula gives exact change on refitting.
                features = design_x[use]
                influence = design_x[test] @ np.linalg.solve(
                    inv + features.T @ features, features.T
                )
            for arm in all_arms:
                out = base
                if arm in alternatives:
                    out = alternatives[arm][test, None, :]
                elif arm != "auto":
                    if arm == "direct":
                        change = outcomes(obs[use]) - outcomes(pred[use])[:, None, :]
                    else:
                        change = updates(arm, obs, other, train, use, pred, loo)
                    if mode == "transfer":
                        change = np.einsum("ij,jdk->idk", influence, change)
                    out = base + change
                err, hard, weight = batch_loss(out, truth)
                if arm == "auto":
                    base_choice = weight
                changes[arm].append(float(np.any(base_choice != weight, axis=0).mean()))
                losses[arm][test] += err / REPEATS
                selected[arm].append(hard)
    return summarize(losses, selected, models, changes)


def summarize(losses, selected, models, changes):
    n = len(losses["auto"])
    ix = np.random.default_rng(SEED).integers(n, size=(10000, n))
    pairs = [(arm, "auto") for arm in ARMS[1:]] + [
        ("fast", "status"),
        ("fast", "synthetic_fast"),
        ("full", "status"),
        ("full", "synthetic_full"),
    ]
    contrasts = {}
    for a, b in pairs:
        diff = losses[a] - losses[b]
        limits = np.quantile(diff[ix].mean(1), [0.025, 0.975], axis=0)
        contrasts[a + " minus " + b] = {
            key: [float(diff.mean(0)[j]), *limits[:, j].tolist()]
            for j, key in enumerate(ENDPOINTS)
        }
    table = {
        k: dict(zip(ENDPOINTS, v.mean(0).tolist(), strict=True))
        for k, v in losses.items()
    }
    for arm, metrics in table.items():
        metrics["priority_slow_fraction"] = float(np.mean(selected[arm]))
        metrics["priority_changed"] = float(np.mean(changes[arm]))
    return {
        "arms": table,
        "differences": contrasts,
        "models": {m: models.count(m) for m in sorted(set(models))},
    }


def main(specialist):
    x, group, values = cases()
    y = np.array([v.mean(0) for v in values])
    results = {}
    for k in BUDGETS:
        obs, other = draws(values, k)
        for mode in ["same_photo", "transfer"]:
            families = (
                ["detector"]
                if specialist
                else ["constant", "photo", "qwen", "detector", "all"]
            )
            results[f"{mode}_{k}"] = evaluate(mode, x, group, y, obs, other, families)
    return results


if __name__ == "__main__":
    print(json.dumps(main("--specialist" in sys.argv), indent=2, allow_nan=False))
