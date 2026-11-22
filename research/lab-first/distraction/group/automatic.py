"""Select controls on development people, freeze, and score group-edit bits on other people."""

import json
import sys
from pathlib import Path

import numpy as np

from autobits import NAMES, records
from autofit import AUTO, DRAWS, HUMAN, STANDING, predict, sampled
from autometrics import describe, interval, score, top, weighted_truth

BOOT = 1000
KEYS = ["brier", "yield_pct"]
ALPHAS = [0, 0.05, 0.15, 0.33]


def votes(items):
    rng = np.random.default_rng(10364)
    return np.stack([sampled(rng, items) for _ in range(DRAWS)])


def decide(k, values):
    return (min if k == "brier" else max)(values, key=lambda i: values[i][k])


def one(p, y, w):
    return {k: float(v[0]) for k, v in score(p, y, w).items()}


def update(p, vote, a):
    return (1 - a) * p + a * vote


def each(xs, k):
    return {n: v[:, :, k] for n, v in xs.items()}


def select():
    items = records()
    picks = votes(items)
    y, w = weighted_truth(items, [2], 0)
    out = {}
    for name in ("new_photo", "historical"):
        standing = name == "historical"
        modes = list(AUTO) + list(STANDING if standing else [])
        scores = predict(items, None, standing)
        out[name] = {}
        for j, target in enumerate(NAMES):
            v = each(scores, j)
            iy = y[:, :, j]
            methods = {s: one(v[s], iy, w) for s in modes}
            picked = {}
            for k in KEYS:
                method = decide(k, methods)
                c = v[method]
                options = {a: one(update(c, picks[:, :, j], a), iy, w) for a in ALPHAS}
                picked[k] = dict(name=method, alpha=decide(k, options))
            out[name][target] = dict(comparators=picked, dev_scores=methods)
    return out


def eval_task(v, vote, truth, cfg, strict):
    # Score selectors on independent worker outcomes under joint and photo-only bootstrap.
    y0, w0 = truth["joint"]
    scores = {k: one(p, y0[:1], w0[:1]) for k, p in v.items()}
    effects = {}
    for key in KEYS:
        params = cfg[key]
        name = params["name"]
        mixture = update(v[name], vote, params["alpha"])
        tag = "item_bit_" + key
        scores[tag] = one(mixture, y0[:1], w0[:1])
        compare = {n: v[n] for n in [*HUMAN, name]}
        compare[tag] = mixture
        effects[key] = {"baseline": name}
        for uncertainty, (y, w) in truth.items():
            if key == "brier":
                vals = {
                    n: (((z * z).mean(0)[None] - 2 * z.mean(0)[None] * y + y) * w).mean(
                        1
                    )
                    for n, z in compare.items()
                }
            else:
                vals = {n: 100 * top(z, y, w) for n, z in compare.items()}
            base = vals[name]
            effects[key][uncertainty] = {
                k: interval(z - base) for k, z in vals.items() if k != name
            }
    y, w = strict
    sensitive = {k: one(p, y, w) for k, p in v.items()}
    return dict(scores=scores, effects=effects, strict=sensitive)


def worker_set(data, panels):
    return set(u for r in data for p in panels for u in r["people"][p]["worker"])


def examine(old, new, panels, freeze):
    cohort = new if new is not None else old
    assert not worker_set(old, [0, 1]).intersection(worker_set(cohort, panels))
    if panels == [3]:
        assert not worker_set(old, [2]).intersection(worker_set(cohort, [3]))
    ys = {
        s: weighted_truth(cohort, panels, BOOT, joint=(s == "joint"))
        for s in ["joint", "photo"]
    }
    ys_strict = weighted_truth(cohort, panels, 0, "strict")
    picks = votes(cohort)
    out = dict(data=describe(cohort, panels))
    for name in ("new_photo", "historical"):
        standing = name == "historical"
        pred = predict(old, new, standing)
        bag = {}
        for j, target in enumerate(NAMES):
            truth = {s: (y[:, :, j], w) for s, (y, w) in ys.items()}
            stric = (ys_strict[0][:, :, j], ys_strict[1])
            comp = freeze[name][target]["comparators"]
            bag[target] = eval_task(each(pred, j), picks[:, :, j], truth, comp, stric)
        y, w = ys["joint"]
        bag["cross_target_pair_top"] = {
            lab: {
                k: 100 * top(p[:, :, i], y[:1, :, 2], w[:1])[0] for k, p in pred.items()
            }
            for i, lab in enumerate(NAMES)
        }
        out[name] = bag
    return out


def run(freeze):
    old = records()
    new = records(confirm=True)
    return dict(
        discovery=examine(old, None, [3], freeze),
        replication=examine(old, new, [3], freeze),
        replication_all=examine(old, new, [2, 3], freeze),
    )


def text(x):
    return json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


if __name__ == "__main__":
    frozen = Path("frozen.json")
    if sys.argv[1:] == ["select"]:
        value = select()
        if frozen.exists():
            assert json.loads(frozen.read_text()) == value
        else:
            frozen.write_text(text(value))
    else:
        answer = run(json.loads(frozen.read_text()))
        Path("auto-results.json").write_text(text(answer))
