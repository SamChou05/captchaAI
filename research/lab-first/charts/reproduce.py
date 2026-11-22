"""Recompute the held-out human forecasts and encoding choices using NumPy only."""

import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = np.load(ROOT / "measurements.npz")
SEEN = DATA["observed"].astype(float)
FOLD, DIST, TASK = (DATA[k] for k in ("fold", "dist", "task"))
GROUP = DIST * 2 + TASK
N = len(FOLD)
BOOT = np.random.default_rng(732).multinomial(24, np.ones(24) / 24, 5000)


def interval(diff, clusters):
    """Paired percentile bootstrap over the original distribution assignments."""
    counts = np.bincount(clusters, minlength=24)
    sums = np.stack(
        [np.bincount(clusters, weights=x, minlength=24) for x in diff.T], axis=1
    )
    w = BOOT[BOOT @ counts > 0]
    dist = (w @ sums) / (w @ counts)[:, None]
    return np.vstack(
        [diff.mean(0), np.quantile(dist, [0.025, 0.975], axis=0)]
    ).T.tolist()


def loss(p, y):
    # y is the probability of a positive response for a randomly chosen held-out reader.
    return p * p + (1 - 2 * p) * y


def residual(probe, prior):
    correct = probe[:, :, 0]
    speed = probe[:, :, 1]
    p, q = prior[:, 0:1], prior[:, 1:2]
    # Timing contributes exactly zero on failed answers, so the second term alone
    # tests retaining only timing from correct answers at a fixed number of attempted taps.
    return np.stack([correct - p, speed - correct * q / p], axis=-1)


def augment(test_signal, cal_signal, target, test_prior, cal_prior, columns):
    out = np.empty_like(target)
    for f in range(6):
        tr = FOLD == (f + 1) % 6
        te = FOLD == f
        x = cal_signal[tr][:, :, columns].reshape(-1, len(columns))
        y = (target[tr] - cal_prior[tr, None, :]).reshape(-1, 2)
        beta = np.linalg.solve(x.T @ x + 0.001 * len(x) * np.eye(len(columns)), x.T @ y)
        out[te] = test_prior[te, None, :] + test_signal[te][:, :, columns] @ beta
    return np.clip(out, 0, 1)


def report(before, after, clusters):
    return {
        "prior": before.mean(0).tolist(),
        "updated": after.mean(0).tolist(),
        "delta": interval(after - before, clusters),
    }


def check():
    human = SEEN[:, :, 0].mean(1)
    qp = DATA["qwen"][:, 0]
    qwen = (np.sign(qp - 0.5) + 1) / 2
    answer = DATA["self"][:, 0]
    big = (answer == DATA["reported_choice"]).astype(float)
    seen = answer != 0
    assert seen.sum() == 72
    result = {}
    items = np.column_stack(
        [human, qwen, SEEN[:, :, 1].mean(1), DATA["under_2400"].mean(1), big]
    )
    for scope, eligible in [
        ("all", np.ones(N, bool)),
        ("assistant", seen),
        ("assistant_after_repair", DATA["display_order"] > 18),
        ("assistant_errors", seen & (big == 0)),
    ]:
        out = {}
        for name, take in [
            ("both", eligible),
            ("means", eligible & (TASK == 1)),
            ("points", eligible & (TASK == 0)),
        ]:
            p = items[take]
            risk = {
                "n": len(p),
                "human": p[:, 0].mean(),
                "qwen": p[:, 1].mean(),
                "human_fast5": p[:, 2].mean(),
                "human_fast24": p[:, 3].mean(),
            }
            if "assistant" in scope:
                risk.update(
                    assistant=p[:, 4].mean(),
                    difference=interval((p[:, 4] - p[:, 0])[:, None], DIST[take])[0],
                )
            out[name] = risk
        result[scope] = out
    estimate = DATA["self"][seen, 1] / 100
    result["assistant_5sec_brier"] = loss(estimate, SEEN[seen, :, 1].mean(1)).mean()
    result["rapid_majority_items"] = int((DATA["under_2400"].mean(1) >= 0.5).sum())
    return result


def forecast():
    """Score all 20 single probes and all 1,140 subsets of three per question."""
    test, cal = DATA["combined"][:, 0], DATA["combined"][:, 1]
    result = {}
    for k in (1, 3):
        ix = np.array(list(combinations(range(20), k)))
        tap = SEEN[:, ix].mean(2)
        y = (SEEN.sum(1, keepdims=True) - k * tap) / (20 - k)
        assert np.allclose(y.mean(1), SEEN.mean(1))
        before = loss(test[:, None, :], y).mean(1)
        stats = {}
        for tag, columns in [("all", [0, 1]), ("pass", [1])]:
            estimate = augment(
                residual(tap, test), residual(tap, cal), y, test, cal, columns
            )
            stats[tag] = report(before, loss(estimate, y).mean(1), DIST)
        result[str(k)] = stats
    return result


def pair_choice():
    """Query distinct people on each chart and evaluate with the remaining readers."""
    prior = DATA["combined"][:, 0]
    cal = DATA["combined"][:, 1]
    out = {}
    for name, y, model in [
        ("same", SEEN, "combined"),
        ("future", DATA["future"], "design"),
    ]:
        base = DATA[model][:, 0]
        inner = DATA[model][:, 1]
        out[name] = {}
        for k in (1, 3):
            if k == 1:
                sample = np.array(list(permutations(range(20), 2)))
            else:
                sample = np.argsort(
                    np.random.default_rng(91).random((1000, 20)), axis=1
                )[:, :6]
            # Use disjoint sets L and R and exclude them both from the outcome panel.
            left, right = sample[:, :k], sample[:, k:]
            ix = np.concatenate([left, right], axis=0)
            tap = SEEN[:, ix].mean(2)
            other = (y.sum(1, keepdims=True) - y[:, ix].sum(2)) / (20 - k)
            pop = (y.sum(1, keepdims=True) - y[:, sample].sum(2)) / (20 - 2 * k)
            updated = augment(
                residual(tap, prior), residual(tap, cal), other, base, inner, [0, 1]
            )
            p, q = np.split(updated, 2, axis=1)
            stats = {k: [] for k in ("all", "close")}
            for g in range(48):
                ids = np.flatnonzero(GROUP == g)
                i, j = np.triu_indices(len(ids), 1)
                i, j = ids[i], ids[j]
                score = base[i, 1] - base[j, 1]
                old = np.sign(score[:, None])
                r = pop[i, :, 1]
                t = pop[j, :, 1]
                new = np.sign(p[i, :, 1] - q[j, :, 1])
                # Single-sided probe: randomize side. Other side keeps initial forecast.
                single = 0.5 * (
                    np.sign(p[i, :, 1] - base[j, None, 1])
                    + np.sign(base[i, None, 1] - q[j, :, 1])
                )
                val = np.stack(
                    [
                        ((r + t + pred * (r - t)) / 2).mean(1)
                        for pred in (old, new, single)
                    ],
                    axis=1,
                )
                uncertain = np.argsort(abs(score))[: len(score) // 3]
                stats["all"].append(val.mean(0))
                stats["close"].append(val[uncertain].mean(0))
            result = {}
            for scope, rows in stats.items():
                v = np.array(rows)
                result[scope] = {
                    "prior": v[:, 0].mean(),
                    "each_chart": v[:, 1].mean(),
                    "one_side_only": v[:, 2].mean(),
                    "delta": interval(v[:, 1:] - v[:, 0:1], np.arange(48) // 2),
                }
            out[name][str(k)] = result
    return out


def values(scores, truth):
    """scores has shape (#candidate templates, #draws, #endpoints)."""
    best = scores >= np.max(scores, axis=0, keepdims=True) - 1e-12
    top = (best * truth).sum(axis=0) / best.sum(axis=0)
    i, j = np.triu_indices(len(truth), 1)
    sign = np.sign(scores[i] - scores[j])
    pairs = 0.5 * (truth[i] + truth[j] + sign * (truth[i] - truth[j]))
    return np.r_[top.mean(axis=0), pairs.mean(axis=(0, 1))]


def learn_rankings():
    """Learn template means from training charts, test selection on unseen distributions."""
    enc = DATA["encoding"]
    num = SEEN.shape[0]
    rng = np.random.default_rng(6623)
    # Sampling actual categorical outcomes per pilot chart. Each draw has different people within chart.
    choose = np.argsort(rng.random((num, 500, 20)), axis=-1)[:, :, :3]
    taps = SEEN[np.arange(num)[:, None, None], choose]
    q = DATA["qwen"]

    def both(x):
        return np.stack([x, x], -1)[:, None]

    labels = {
        "one_tap": taps[:, :, 0, :],
        "three_taps": taps.mean(2),
        "twenty": SEEN.mean(1)[:, None, :],
        "model_ease": both(q[:, 1]),
        "model_truth_prob": both(q[:, 0]),
        "model_correct": both((np.sign(q[:, 0] - 0.5) + 1) / 2),
    }
    pred = {name: np.zeros_like(lab) for name, lab in labels.items()}
    for f in range(6):
        for task in [0, 1]:
            for template in range(12):
                same = (TASK == task) & (enc == template)
                train = (FOLD != f) & same
                test = (FOLD == f) & same
                assert train.sum() in (19, 20)
                for name, lab in labels.items():
                    pred[name][test] = lab[train].mean(axis=0)
    pred["large_history"] = DATA["design"][:, 0, None, :]
    pred["random"] = both(np.zeros(num))
    # Q1 on a common x/y position. Category indicated by color for value comparison and by position for mean.
    rule = ((TASK == 0) & np.isin(enc, [0, 6])) | (
        (TASK == 1) & np.isin(enc, [2, 3, 8, 9])
    )
    pred["position_rule"] = both(rule.astype(float))
    test = DATA["future"].mean(1)[:, None, :]
    vals = {k: [] for k in pred}
    for group in range(48):
        ids = GROUP == group
        for k, p in pred.items():
            vals[k].append(values(p[ids], test[ids]))
    v = {k: np.array(z) for k, z in vals.items()}
    all_values = {
        "metrics": [
            "best_correct",
            "best_correct_5s",
            "choose_between_two_correct",
            "choose_between_two_correct_5s",
        ]
    }
    for name, idx in [
        ("all", np.arange(48)),
        ("points", np.arange(0, 48, 2)),
        ("means", np.arange(1, 48, 2)),
    ]:
        record = {"scores": {k: z[idx].mean(0).tolist() for k, z in v.items()}}
        for arm in ["one_tap", "three_taps"]:
            record[arm + "_minus"] = {
                k: interval((v[arm] - z)[idx], idx // 2)
                for k, z in v.items()
                if k != arm
            }
        all_values[name] = record
    return all_values


if __name__ == "__main__":
    assert N == 575 and SEEN.shape == (575, 20, 2)
    result = {
        "timing": json.loads(DATA["timing"].item()),
        "verification": check(),
        "forecast": forecast(),
        "selection": pair_choice(),
        "learning": learn_rankings(),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
