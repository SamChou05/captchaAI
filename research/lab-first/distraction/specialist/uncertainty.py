"""Sensitivity to jointly reweighting donor and outcome participants."""

import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from compare import augmented, check_people, role
from confirm.run import (
    BOOT,
    bootstrap,
    format_input,
    model,
    pick,
    score,
    source,
    tables,
    targets,
)

ROOT = Path("..")
TRIALS = 32


def slopes(old, new, standing, test, keys):
    basis = np.zeros((1 + len(keys), len(new), 4))
    for d, k in enumerate(keys):
        basis[d + 1, :, k] = 1.0
    probe = format_input(new, basis, keys, standing)
    draws = {k: pick(old, [k], 16, 3) for k in role(test)}
    p = []
    for target, donor in permutations(role(test), 2):
        X = format_input(old, draws[donor], keys, standing)
        p.append(model(X, source(old, target), probe))
    out = np.mean(p, axis=0)
    # The predictors are linear in the mean of the three new review features.
    return out[0], (out[1:] - out[:1])[:, 0]


def weighted_choices(new, review, weights, rng):
    features = []
    for row in new:
        people = np.concatenate([row["panel"][r]["workers"] for r in review])
        vals = np.concatenate([row["panel"][r]["features"][:, :3] for r in review])
        assert len(np.unique(people)) == len(people)
        race = (
            rng.exponential(size=(len(weights), TRIALS, len(people)))
            / weights[:, None, people]
        )
        ix = np.argpartition(race, 2, axis=-1)[..., :3]
        features.append(vals[ix].mean(axis=-2))
    return np.stack(features, axis=2)


def score_boot(pred, truth, photos):
    # Every donor realization is different for each bootstrap, unlike confirm.run.score.
    ix = np.argsort(-pred[..., 0], axis=-1)
    w = np.take_along_axis(photos[:, None, :], ix, axis=-1)
    y = np.take_along_axis(truth[:, None, :, 0], ix, axis=-1)
    n = photos.shape[1]
    quota = n // 2
    use = np.minimum(w, np.maximum(0, quota - (w.cumsum(-1) - w)))
    hit = (use * y).sum(axis=-1).mean(axis=-1) / quota
    put = (pred[..., 0] >= pred[..., 1]).mean(1)
    accepted = put * truth[:, :, 0] + (1 - put) * truth[:, :, 1]
    return np.column_stack([hit, (accepted * photos).mean(axis=1)])


def compute(key, collection):
    aux = dict(np.load(collection + "_scores.npz"))
    data = np.load(key + "_forecasts.npz")
    allowed = set(aux["ids"][: len(aux["fold"])])
    old = [r for r in tables(ROOT, False) if r["id"] in allowed]
    records = {r["id"]: r for r in tables(ROOT / collection, True)}
    new = [records[k] for k in data["ids"]]
    workers, photos = bootstrap(new, BOOT)
    direct = np.asarray([r["direct"] for r in new])[None]
    rng = np.random.default_rng(13733)
    standing = key == "standing"
    per_panel = {}
    gain = defaultdict(list)
    for i, test in enumerate(data["panels"]):
        check_people(old, new, test, standing)
        a, b, _ = augmented(old, new, aux, test)
        y = targets(new, test, workers)
        a0 = data["specialist"][i]
        store = {
            "specialist": score(a0, y, photos),
            "blend_specialist": score(0.5 * (a0 + direct), y, photos),
        }
        coeff = {}
        review = role(test) if test < 4 else [9 - test]
        recorded = pick(new, review, 64, 3)
        for label, keys in [("spec_point3", [0, 1, 2]), ("spec_active3", [0])]:
            intercept, slope = slopes(a, b, standing, test, keys)
            pred = intercept + recorded[:, :, keys] @ slope
            assert np.allclose(pred, data[label][i], atol=1e-12)
            coeff[label] = intercept, slope
            store[label] = np.empty((BOOT + 1, 2))
            store[label][0] = score(pred, y[:1], photos[:1])[0]
        for start in range(1, BOOT + 1, 25):
            sl = slice(start, start + 25)
            obs = weighted_choices(new, review, workers[sl], rng)
            for name, (intercept, slope) in coeff.items():
                pred = intercept + obs[..., : len(slope)] @ slope
                store[name][sl] = score_boot(pred, y[sl], photos[sl])
        per_panel[int(test)] = {k: v[0].tolist() for k, v in store.items()}
        for k, v in store.items():
            if k != "spec_point3":
                gain[k].append(store["spec_point3"] - v)
    contrast = {}
    for k, v in gain.items():
        avg = np.asarray(v).mean(axis=0)
        contrast[k] = np.vstack(
            [avg[0], np.quantile(avg[1:], [0.025, 0.975], axis=0)]
        ).T.tolist()
    return {"per_panel": per_panel, "point3_minus": contrast}


def main():
    results = {}
    for key in ["screened", "standing", "initial_only", "unselected"]:
        results[key] = compute(key, "unselected" if key == "unselected" else "confirm")
        print(key, flush=True)
    Path("uncertainty.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
