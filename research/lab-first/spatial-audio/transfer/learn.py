"""Cross-fit 128 directional judgments for prediction and rendering selection."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import DIRECTIONS, GRID, angle, unit
from prepare import prepare
from verify import bootstrap, diff

DRAWS = 20


def blocks(d):
    person = d["person"]
    az = GRID[d["index"], 0]
    for p, a in np.unique(np.column_stack([person, az]), axis=0):
        test = (person == p) & (az == a)
        pool = (person != p) & (az != a)
        for attr in ["voice", "sentence"]:
            pool &= ~np.isin(d[attr], d[attr][test])
        yield np.flatnonzero(test), pool


def predict(x, target, train, test):
    a = x[train]
    mu = a.mean(axis=0)
    sd = np.maximum(a.std(axis=0), 0.05)
    xt = (x[test] - mu) / sd
    a = (a - mu) / sd
    responses = np.stack([v[train] for v in target.values()], axis=1)
    y = responses.reshape(len(a), -1)
    lhs = a.T @ a + np.eye(a.shape[1]) * (0.1 * len(a))
    pred = xt @ np.linalg.solve(lhs, a.T @ y) + y.mean(axis=0)
    return dict(
        zip(target, pred.reshape(len(test), len(target), -1).transpose(1, 0, 2))
    )


def fit(d, x, labels, elig, ok):
    rng = np.random.default_rng(79419)
    group = {"human": labels["human"], "bayes": labels["bayes"]}
    n = len(x)
    fits = defaultdict(lambda: np.full((DRAWS, n, 4), np.nan))
    attempts = defaultdict(list)
    pool_n = defaultdict(list)
    for test, pool in blocks(d):
        split = np.flatnonzero(pool)
        side = split[elig["side"][split]]
        for name, seq in [("full", split), ("side", side)]:
            pool_n[name].append(len(seq))
            assert len(seq) >= 128
        for draw in range(DRAWS):
            tr = rng.choice(split, 128, replace=False)
            observations = predict(x, group, tr, test)
            observations["metadata_human"] = predict(
                x[:, :11], {"human": group["human"]}, tr, test
            )["human"]
            data = [("full", observations)]
            for name, source in [
                ("side", rng.choice(side, 128, replace=False)),
                ("45", tr),
            ]:
                passed = source[ok[name]["human"][source]]
                attempts[name].append(len(passed))
                conditions = {
                    "bit": labels[name + "bit"],
                    "hybrid": labels[name + "hybrid"],
                }
                obs = predict(x, {**group, **conditions}, source, test)
                valid = predict(x, {**group, "bit": conditions["bit"]}, passed, test)
                for k, v in valid.items():
                    obs["passed_" + k] = v
                data.append((name, obs))
            for key, observations in data:
                for method, arr in observations.items():
                    fits[key + "/" + method][draw, test] = arr
    assert all(np.isfinite(v).all() for v in fits.values())
    summary = {
        "mean_accept_per_128": {k: np.mean(v) for k, v in attempts.items()},
        "available": {k: [min(v), max(v)] for k, v in pool_n.items()},
    }
    return fits, summary


def predictions(d, labels, fits, cue):
    y = labels["human"]
    intended = np.column_stack([np.zeros(len(y)), DIRECTIONS[d["index"]]])
    pred = {"intended": intended[None], "specialist": labels["bayes"][None], **fits}
    predicted = defaultdict(dict)
    for key, v in pred.items():
        predicted["point_angle"][key] = angle(unit(v[:, :, 1:]), y[None, :, 1:])
        predicted["point_mse"][key] = np.sum(
            (v[:, :, 1:] - y[None, :, 1:]) ** 2, axis=-1
        )
        predicted["error_mae"][key] = abs(v[:, :, 0] - y[None, :, 0])
    choose = {
        k: v[:, :, 0].reshape(len(v), -1, 2).argmin(-1)
        for k, v in pred.items()
        if k != "intended"
    }
    paired = y[:, 0].reshape(-1, 2)
    choose["cue"] = cue.reshape(1, -1, 2).argmin(-1)
    choose["generic"] = np.zeros((1, len(paired)), int)
    choose["personal"] = np.ones((1, len(paired)), int)
    selection = defaultdict(dict)
    for key, ix in choose.items():
        error = paired[np.arange(len(paired)), ix]
        selection["angular_error"][key] = error
        selection["precision"][key] = (error < 45.0).astype(float)
        selection["use_personal"][key] = ix
    return predicted, selection


def contrasts(v, selection, policy):
    human = "full/human" if policy == "full" else policy + "/passed_human"
    compare = ["specialist", "full/bayes", "full/metadata_human"]
    compare += ["generic", "personal", "cue"] if selection else ["intended"]
    if policy != "full":
        compare += [
            policy + "/" + k
            for k in ["human", "bayes", "bit", "passed_bayes", "passed_bit"]
        ]
    diff = {human + "_minus_" + k: v[human] - v[k] for k in compare}
    if policy != "full":
        k = policy + "/hybrid"
        diff[k + "_minus_bit"] = v[k] - v[policy + "/bit"]
    return diff


def summarize(d, metrics, elig, selection=False):
    step = 2 if selection else 1
    outline = {}
    for policy in ["full", "side", "45"]:
        take = elig["side" if policy == "side" else "45"][::step]
        person = d["person"][::step][take]
        ix = d["index"][::step][take]
        w = bootstrap(person, ix)
        result = {"observations": int(take.sum())}
        for name, res in metrics.items():
            values = {
                k: a[:, take]
                for k, a in res.items()
                if "/" not in k or k.startswith(("full/", policy + "/"))
            }
            cmp = contrasts(values, selection, policy)
            effects = {k: diff(u.mean(axis=0), w) for k, u in cmp.items()}
            summary = {
                "scores": {k: round(u.mean(), 6) for k, u in values.items()},
                "differences": effects,
            }
            if name in ["angular_error", "point_angle"]:
                summary["allocation_sd"] = {
                    k: round(u.mean(axis=1).std(), 5) for k, u in cmp.items()
                }
                summary["person_scores"] = {
                    k: [round(u[:, person == p].mean(), 4) for p in np.unique(person)]
                    for k, u in values.items()
                }
            result[name] = summary
        outline[policy] = result
    return outline


def main():
    d, x, labels, cue, elig, ok = prepare()
    fits, study = fit(d, x, labels, elig, ok)
    predicted, selection = predictions(d, labels, fits, cue)
    out = {
        "study": study,
        "prediction": summarize(d, predicted, elig),
        "selection": summarize(d, selection, elig, True),
    }
    Path("results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
