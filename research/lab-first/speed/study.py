"""Test whether a human speed judgment improves the selected rendered video."""

import json
import sys
from collections import defaultdict

import numpy as np

from people import EVENTS, ROOT, SPEED, STEP, save, split


def features():
    clips = [json.loads(r) for r in (ROOT / "osf_speed.jsonl").read_text().splitlines()]
    exact = {
        r["id"]: r["speed"]
        for r in map(json.loads, (ROOT / "exact.jsonl").read_text().splitlines())
    }
    vals = {
        k: np.empty((3, 3))
        for k in ["fast", "raw", "flow", "duration", "true", "flow_mean", "change"]
    }
    for r in clips:
        key = r["id"].split("_")
        i = EVENTS.index(key[0])
        j = SPEED.index(key[-1])
        row = {
            "fast": r["log_speed"] / STEP,
            "raw": np.log(exact[r["id"]]) / STEP,
            "duration": np.log(r["frames"] / r["fps"]) / STEP,
            "flow": np.log(r["flow_rms"]) / STEP,
            "true": j - 1,
            "flow_mean": np.log(r["flow_mean"]) / STEP,
            "change": np.log(r["pixel_change"]) / STEP,
        }
        for k, v in row.items():
            vals[k][i, j] = v
    return vals


def learn(x, y, fit):
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    m = fit.ravel()
    scale = flat[m].std(axis=0)
    z = (flat - flat[m].mean(0)) / np.maximum(scale, 1e-5)
    avg = y[fit].mean()
    w = np.linalg.solve(
        z[m].T @ z[m] + 0.05 * np.eye(shape[-1]), z[m].T @ (y[fit] - avg)
    )
    return (avg + z @ w).reshape(shape[:2])


def forecasts(vals, outer=None):
    results = {"fast": vals["fast"], "raw": vals["raw"], "metadata": vals["true"]}
    specs = {
        "flow": ["flow"],
        "duration": ["duration"],
        "calibrated": ["raw"],
        "motion": ["raw", "flow", "flow_mean", "change"],
        "full": ["raw", "flow", "flow_mean", "change", "duration"],
    }
    for key, parts in specs.items():
        x = np.stack([vals[k] for k in parts], axis=2)
        output = np.empty((3, 3))
        for e in range(3):
            train = np.ones((3, 3), bool)
            train[e] = False
            if outer is not None:
                train[outer] = False
            output[e] = learn(x, vals["true"], train)[e]
        results[key] = output
    return results


def lower(a, b):
    return 0.5 + 0.5 * np.sign(np.abs(b) - np.abs(a))


def shrink(model, rate, answer, old, e, n):
    # Train on people and two events outside the test observations.
    top = bottom = 0.0
    for case in range(3):
        if case == e:
            continue
        for k in range(3):
            observed = answer[(rate[:, case] == k - 1) & old, case]
            v = model[case, k]
            diff = observed.mean() - v
            top += diff * (k - 1 - v)
            bottom += diff**2 + observed.var() / n
    return float(np.clip(top / max(1e-8, bottom), 0, 1))


def choose(model, rate, answer, numeric, fold):
    seed = np.random.default_rng(574)
    nested = [forecasts(features(), e) for e in range(3)]
    result = defaultdict(lambda: np.zeros((5, 3, 2)))
    for group in range(5):
        pool = fold != group
        for e in range(3):
            real = []
            numeric_sets = []
            for k in range(3):
                donor = pool & (rate[:, e] == k - 1)
                real.append(answer[donor, e])
                numeric_sets.append(numeric[donor, e][np.isfinite(numeric[donor, e])])
            for pos in [0, 1]:
                key = group, e, pos
                result["random"][key] = 0.5
                for name, x in model.items():
                    a, b = x[e, pos : pos + 2]
                    result[name][key] = lower(a, b)
                    result[name + "_one_input"][key] = 0.5 * (
                        lower(a, a + 1) + lower(b - 1, b)
                    )
                for name, sets in [("human", real), ("numeric", numeric_sets)]:
                    a, b = sets[pos : pos + 2]
                    result[name][key] = 0.5 * (
                        np.mean(lower(a, a + 1)) + np.mean(lower(b - 1, b))
                    )
                # A separate policy with one independent response for each candidate.
                a, b = real[pos : pos + 2]
                result["two_ratings"][key] = np.mean(lower(a[:, None], b[None, :]))
                for n in [1, 3, 8]:
                    obs = [
                        p if n == 1 else seed.choice(p, (2000, n)).mean(1)
                        for p in real[pos : pos + 2]
                    ]
                    for nm in ["raw", "duration", "motion", "full"]:
                        prior = model[nm]
                        # Model-to-model estimates for other events are excluded
                        # from target use during tuning by constructing weights below.
                        weight = shrink(nested[e][nm], rate, answer, pool, e, n)
                        for off, k in enumerate((pos, pos + 1)):
                            x = prior[e, k]
                            synth = np.clip(np.rint(x), -1, 1)
                            for source, vote in [("human", obs[off]), ("auto", synth)]:
                                new = x + weight * (vote - x)
                                candidate = new - off
                                result[f"{nm}_{source}_{n}"][key] += 0.5 * np.mean(
                                    lower(candidate, candidate + 1)
                                )
    return result


def decision(pred):
    group, fold, rate, answer, numeric = split()
    policies = choose(pred, rate, answer, numeric, fold)
    values = np.stack(list(policies.values()))
    # Outcome is the chance a held-out viewer labels the selected clip normal.
    # Bootstrap participant records within assignment × fixed test fold. This
    # preserves coverage of every event/speed in every fold and their dependence.
    seed = np.random.default_rng(9506)
    weights = np.ones((5001, len(group)))
    for j in range(5):
        for g in range(1, 7):
            ids = (fold == j) & (group == g)
            count = int(ids.sum())
            weights[1:, ids] = seed.multinomial(count, np.ones(count) / count, 5000)
    outcome = np.zeros((len(values), 5001))
    casewise = {}
    for e in range(3):
        for pos in [0, 1]:
            here = np.zeros_like(outcome)
            for j in range(5):
                prob = values[:, j, e, pos, None]
                for candidate, w in [(pos, prob), (pos + 1, 1 - prob)]:
                    mask = (fold == j) & (rate[:, e] == candidate - 1)
                    panel = weights[:, mask] @ (answer[mask, e] == 0) / mask.sum()
                    here += w * panel / 5
            outcome += here / 6
            casewise[EVENTS[e] + " " + str(pos)] = dict(
                zip(policies, here[:, 0], strict=True)
            )

    def interval(x):
        return {
            "point": float(x[0]),
            "ci95": np.quantile(x[1:], [0.025, 0.975]).tolist(),
        }

    lookup = dict(zip(policies, outcome, strict=True))
    chance = {
        k: float(np.mean(np.stack([1 - x[:, :, 0], x[:, :, 1]])))
        for k, x in policies.items()
    }
    diffs = {}
    for name in [
        "human",
        "numeric",
        "raw_human_1",
        "raw_human_3",
        "raw_human_8",
        "motion_human_1",
        "full_human_1",
        "duration_human_1",
    ]:
        for baseline in [
            "raw",
            "raw_one_input",
            "motion",
            "full",
            "duration",
            "metadata",
            "human",
            "raw_auto_1",
        ]:
            if name != baseline:
                diffs[f"{name} minus {baseline}"] = interval(
                    lookup[name] - lookup[baseline]
                )
    return {
        "normal_rate": {k: interval(v) for k, v in lookup.items()},
        "physical_original": chance,
        "casewise": casewise,
        "difference": diffs,
    }


def run():
    v = features()
    pred = forecasts(v)
    result = decision(pred)
    result["log_predictions"] = {k: v.tolist() for k, v in pred.items()}
    return result


if __name__ == "__main__":
    r = run()
    save("selection.json", r, "--check" in sys.argv)
    for k, v in r["normal_rate"].items():
        print(k, round(v["point"], 3), round(r["physical_original"][k], 3))
