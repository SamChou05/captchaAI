"""Evaluate a one-time release choice using independent photographs for the outcome."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csv

from fits import FAMILIES, ROOT, dino_only, load, train

BUDGETS = (4, 16, 32)
DRAWS = 12000


def panels(d, fitted, f, excluded=()):
    key = "_".join(map(str, sorted([f, *excluded])))
    ids = fitted[key + "ids"]
    predictions = fitted[key]
    mask = d["groups"][ids, 0] == f
    rows = ids[mask]
    z = predictions[mask]
    for pair in np.unique(d["model"][rows], axis=0):
        use = np.all(d["model"][rows] == pair, axis=1)
        yield pair, rows[use], z[use]


def tune(d, fitted, f):
    """Learn how much to trust a handful of labels using historical product lines."""
    count = len(fitted["names"])
    square = np.zeros(count)
    numerator = np.zeros(count)
    denominator = {k: np.zeros(count) for k in BUDGETS}
    for g in np.unique(d["groups"][d["same"], 0]):
        if g == f:
            continue
        for pair, idx, pred in panels(d, fitted, g, (f,)):
            rng = np.random.default_rng(32954)
            n = len(idx)
            q = d["q"][idx, None]
            for _ in range(100):
                order = rng.permutation(n)
                pilot = order[: n // 2]
                target = q[order[n // 2 :]].mean()
                auto = pred[pilot].mean(0)
                error = q[pilot] - pred[pilot]
                correction = error.mean(0)
                discrepancy = target - auto
                square += discrepancy**2
                numerator += correction * discrepancy
                for k in BUDGETS:
                    assert len(pilot) >= k
                    variance = (1 - k / len(pilot)) * error.var(0, ddof=1) / k
                    vote_noise = (q[pilot] * (1 - q[pilot])).mean() / k
                    denominator[k] += correction**2 + variance + vote_noise
    best = square.argmin()
    weights = {
        k: np.clip(numerator[best] / denominator[k][best], 0, 1) for k in BUDGETS
    }
    return best, weights


def holdout(d, pair):
    final = np.unique(d["photo"][~d["train"]])
    gold = np.full(len(final), np.nan)
    unseen = ~d["train"] & np.all(d["model"] == pair, axis=1)
    gold[np.searchsorted(final, d["photo"][unseen])] = d["q"][unseen]
    return gold


def moment(x):
    return (x.mean(), x.var(), np.mean((x > 0.5) + 0.5 * (x == 0.5)))


def forecast(d, z):
    more = np.random.default_rng(82019)
    outcomes = []
    names = z["names"]
    rng = np.random.default_rng(390112)
    for f in np.unique(d["groups"][d["same"], 0]):
        best, weights = tune(d, z, f)
        for pair, idx, pred in panels(d, z, f):
            gold = holdout(d, pair)
            assert len(set(d["photo"][idx])) == len(idx)
            p = pred[:, best]
            q = d["q"][idx]
            mean = float(np.mean(p))
            values = {}
            for j, name in enumerate(names):
                values[str(name)] = moment(np.array([np.mean(pred[:, j])]))
            values["auto"] = moment(np.array([mean]))
            values["all_votes"] = moment(q.mean(keepdims=True))
            order = np.argsort(rng.random((DRAWS, len(idx))), axis=1)[:, : max(BUDGETS)]
            ballots = rng.random(order.shape) < q[order]
            for k in BUDGETS:
                votes = ballots[:, :k]
                residual = (votes - p[order[:, :k]]).mean(1)
                values[f"panel{k}"] = moment(votes.mean(1))
                values[f"update{k}"] = moment(
                    np.clip(mean + weights[k] * residual, 0, 1)
                )
                values[f"fixed{k}"] = moment(
                    np.clip(mean + k / (k + 16) * residual, 0, 1)
                )
            # Larger pilot panels, analyzed after measuring the planned small budgets.
            ids = np.argsort(more.random((DRAWS, len(idx))), axis=1)[:, :64]
            hit = more.random(ids.shape) < q[ids]
            values["panel64"] = moment(hit.mean(1))
            values["fixed64"] = moment(
                np.clip(mean + 0.8 * (hit - p[ids]).mean(1), 0, 1)
            )
            a, b = d["votes"][idx].astype(int).T
            for n in (1, 3):
                per = more.hypergeometric(a, b, n, size=(DRAWS, len(idx)))
                values[f"panel_all_photos_{n}"] = moment(per.mean(1) / n)
            outcomes.append(
                {
                    "family": FAMILIES[f],
                    "editors": d["editors"][pair].tolist(),
                    "training": len(idx),
                    "target": gold,
                    "primary": str(names[best]),
                    "weights": weights,
                    "values": values,
                }
            )
    return outcomes


def evaluate(q, est):
    mean, var, prob = est
    vote = prob * q + (1 - prob) * (1 - q)
    win = 0.5 + np.sign(q - 0.5) * (prob - 0.5)
    sq = (q - mean) ** 2 + var
    return {
        "preference": vote.mean(-1),
        "rmse": np.sqrt(sq.mean(-1)),
        "majority": win.mean(-1),
    }


def summarise(results, tests=None, matched=False):
    choices = results[0]["values"]
    votes = np.array([s["target"] for s in results]).T
    q = np.nanmean(votes, 0)
    # Resample original photos together across output matchups.
    counts = np.random.default_rng(9226).multinomial(
        len(votes), [1 / len(votes)] * len(votes), size=10000
    )
    qboot = (counts @ np.nan_to_num(votes)) / (counts @ np.isfinite(votes))
    estimates = {}
    scores = {}
    rep = {}
    for method in choices:
        z = np.array([r["values"][method] for r in results]).T
        estimates[method] = z
        scores[method] = evaluate(q, z)
        rep[method] = evaluate(qboot, z)
    out = {}
    if tests is None:
        tests = [
            (k, "auto")
            for k in choices
            if k.startswith(("update", "fixed", "panel", "all_votes"))
        ]
    for method, comparator in tests:
        a = scores[method]
        b = scores[comparator]
        deltas = {}
        chance = estimates[method][2]
        prior = estimates[comparator][2]
        deltas["change_rate"] = float(np.mean(abs(chance - prior)))
        for metric in a:
            diff = rep[method][metric] - rep[comparator][metric]
            deltas[metric] = [
                float(a[metric] - b[metric]),
                *np.quantile(diff, [0.025, 0.975]).tolist(),
            ]
        names = np.array([r["family"] for r in results])
        effects = (chance - prior) * (2 * q - 1)
        deltas["omit_family"] = {
            s: float(np.mean(effects[names != s])) for s in np.unique(names)
        }
        deltas["equal_family_gain"] = float(
            np.mean([effects[names == s].mean() for s in np.unique(names)])
        )
        out[method + "_" + comparator] = deltas
    detail = []
    for i, row in enumerate(results):
        v = {
            name: row[name]
            for name in ["family", "editors", "training", "weights", "primary"]
        }
        v["test"] = int(np.isfinite(row["target"]).sum())
        v["actual_A"] = float(q[i])
        v["auto_A"] = float(estimates["auto"][0, i])
        if "all_votes" in estimates:
            v["all_votes_A"] = float(estimates["all_votes"][0, i])
        variants = (
            ["vision4", "vision16", "human4", "human16", "both4", "both16"]
            if matched
            else ["update4", "update16"]
        )
        for key in variants:
            v[f"choose_A_{key}"] = float(estimates[key][2, i])
            v[f"gain_{key}"] = float(
                (estimates[key][2, i] - estimates["auto"][2, i]) * (2 * q[i] - 1)
            )
        detail.append(v)
    return {
        "perfect": np.maximum(q, 1 - q).mean(),
        "scores": scores,
        "difference": out,
        "decisions": detail,
    }


K = (4, 16)


def labels(n):
    response = np.full(n, np.nan)
    with (ROOT / "readers.csv").open() as file:
        for r in csv.DictReader(file):
            response[int(r["row"])] = float(
                (r["choice"] == "A") != bool(int(r["flipped"]))
            )
    assert np.isfinite(response).sum() == 272
    return response


def combine(second, cross):
    grid = np.array(
        [(0.0, 0.0)]
        + [(a / 20, b / 20) for a in range(21) for b in range(21 - a) if a + b]
    )
    loss = -2 * grid @ cross + np.einsum("ni,ij,nj->n", grid, second, grid)
    result = {}
    for name, mask in (
        ("vision", grid[:, 1] == 0),
        ("human", grid[:, 0] == 0),
        ("both", np.ones(len(grid), bool)),
    ):
        result[name] = grid[mask][loss[mask].argmin()]
    return result


def estimates(d, idx, pred, response):
    measured = np.isfinite(response[idx])
    values = idx[measured]
    assert len(values) == 16
    x = pred[measured]
    y = d["q"][values]
    v = response[values]
    center = pred.mean()
    return x, y, v, center, measured


def fit(d, z, f, choice, response):
    second = {k: np.zeros((2, 2)) for k in K}
    cross = np.zeros(2)
    for g in np.unique(d["groups"][d["same"], 0]):
        if g == f:
            continue
        for pair, idx, pred in panels(d, z, g, (f,)):
            p, y, v, center, measured = estimates(d, idx, pred[:, choice], response)
            target = d["q"][idx[~measured]].mean() - center
            resid = np.stack([v - p, y - p], axis=-1)
            mu = resid.mean(0)
            cross += target * mu
            for k in K:
                noise = np.cov(resid.T) * (1 - k / 16) / k
                noise[1, 1] += np.mean(y * (1 - y)) / k
                second[k] += np.outer(mu, mu) + noise
    return {k: combine(second[k], cross) for k in K}


def matched(d, z):
    response = labels(len(d["photo"]))
    rng = np.random.default_rng(82237)
    records = []
    for family in np.unique(d["groups"][d["same"], 0]):
        best, _ = tune(d, z, family)
        coeff = fit(d, z, family, best, response)
        for pair, idx, pred in panels(d, z, family):
            p, y, v, center, _ = estimates(d, idx, pred[:, best], response)
            gold = holdout(d, pair)
            order = np.argsort(rng.random((DRAWS, len(y))), axis=1)
            answers = rng.random(order.shape) < y[order]
            values = {"auto": moment(np.array([center]))}
            for k in K:
                indices = order[:, :k]
                visual = v[indices].mean(1)
                human = answers[:, :k].mean(1)
                bias = p[indices].mean(1)
                attributes = np.column_stack((visual - bias, human - bias))
                for method, w in coeff[k].items():
                    values[f"{method}{k}"] = moment(
                        np.clip(center + attributes @ w, 0, 1)
                    )
                values[f"panel{k}"] = moment(human)
                values[f"vlm{k}"] = moment(visual)
            records.append(
                {
                    "family": FAMILIES[family],
                    "editors": d["editors"][pair].tolist(),
                    "training": len(idx),
                    "target": gold,
                    "primary": str(z["names"][best]),
                    "weights": {
                        k: {name: w.tolist() for name, w in arm.items()}
                        for k, arm in coeff.items()
                    },
                    "values": values,
                }
            )
    tests = [(f"{kind}{k}", f"vision{k}") for kind in ("human", "both") for k in K] + [
        (f"vision{k}", "auto") for k in K
    ]
    return summarise(records, tests, matched=True)


def main():
    d = load()
    fits = train(d)
    report = {}
    for name, z in [("planned", fits), ("dino", dino_only(d, fits))]:
        report[name] = {
            "population": summarise(forecast(d, z)),
            "matched": matched(d, z),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
