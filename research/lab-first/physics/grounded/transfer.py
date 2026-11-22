"""Learn a rating predictor from 64 examples and assess it on new prompts and people."""

import numpy as np
from common import (
    AXES,
    DRAWS,
    MODEL_NAMES,
    bands_for,
    data_arrays,
    interval,
    pack,
    predict,
    splits,
    two_scores,
)


def top_half(v):
    n = len(v) // 2
    cutoff = np.sort(v)[-n]
    always = v > cutoff
    tied = v == cutoff
    return always.astype(float) + (n - always.sum()) / tied.sum() * tied


def collect(rows, gram):
    n = len(rows)
    teacher = {
        name: np.stack([np.stack([r[name], r[name + "_pos"]], axis=-1) for r in rows])[
            :, :2
        ]
        for name in MODEL_NAMES
    }
    x = data_arrays(rows)
    xc = data_arrays(rows, with_codex=True)
    predictions = {}
    retained = {}
    target = np.stack(
        [
            two_scores(np.stack(list(r["votes"].values()))[:, :2]).mean(axis=0)
            for r in rows
        ]
    )
    moment = np.stack(
        [
            (two_scores(np.stack(list(r["votes"].values()))[:, :2]) ** 2).mean(axis=0)
            for r in rows
        ]
    )
    for fi, (test, people) in enumerate(splits(rows)):
        te = np.flatnonzero(test)
        eligible = [i for i in np.flatnonzero(~test) if people[i]]
        rng = np.random.default_rng(63142 + fi)
        for j in range(DRAWS):
            chosen = rng.choice(eligible, 64, replace=False)
            ballots = np.stack(
                [list(people[k].values())[rng.integers(len(people[k]))] for k in chosen]
            )[:, :2]
            labels = two_scores(ballots)
            arms = {name: v[te] for name, v in teacher.items()}
            arms["average"] = (arms["phyjudge"] + arms["qwen"]) / 2
            arms["population"] = np.broadcast_to(
                labels.mean(axis=0), arms["average"].shape
            )
            original = teacher["phyjudge"]
            arms["shift"] = original[te] + (labels - original[chosen]).mean(axis=0)
            sources = {"human": labels, "shuffled": rng.permutation(labels)}
            sources.update({name: v[chosen] for name, v in teacher.items()})
            dummy = np.zeros((n, len(sources) * 4))
            dummy[chosen] = np.stack(list(sources.values()), axis=1).reshape(64, -1)
            # Fit all criteria and sources in one call without sharing parameters across outputs.
            prediction = predict(x, dummy, np.ones(n), chosen, te).reshape(
                len(te), len(sources), 2, 2
            )
            rich = predict(xc, dummy, np.ones(n), chosen, te).reshape(
                len(te), len(sources), 2, 2
            )
            # Frozen PE-Core kernel ridge, centered on the training items.
            train_kernel = gram[np.ix_(chosen, chosen)]
            test_kernel = gram[np.ix_(te, chosen)]
            mean = train_kernel.mean(axis=0)
            train_kernel = train_kernel - mean - mean[:, None] + mean.mean()
            test_kernel = (
                test_kernel
                - mean
                - test_kernel.mean(axis=1, keepdims=True)
                + mean.mean()
            )
            scale = train_kernel.diagonal().mean()
            y = dummy[chosen]
            beta = np.linalg.solve(
                train_kernel + scale * np.eye(len(chosen)), y - y.mean(axis=0)
            )
            kernel_pred = (test_kernel @ beta + y.mean(axis=0)).reshape(
                len(te), len(sources), 2, 2
            )
            for i, name in enumerate(sources):
                arms["model_" + name] = prediction[:, i]
                arms["all_" + name] = rich[:, i]
                arms["features_" + name] = kernel_pred[:, i]
            # Restricted affine calibration using the same training labels and a single prior.
            calib = np.zeros((len(te), 2, 2))
            for a in (0, 1):
                calib[:, a] = predict(
                    original[:, a, :1],
                    dummy[:, 2 * a : 2 * (a + 1)],
                    np.ones(n),
                    chosen,
                    te,
                )
            arms["calibrated"] = calib
            for name, v in arms.items():
                if name not in predictions:
                    predictions[name] = np.zeros((n, 2, 3))
                    retained[name] = np.zeros((n, 2, 2))
                p = np.clip(v, [1, 0], [5, 1])
                loss = moment[te] - 2 * p * target[te] + p * p
                predictions[name][te, :, :2] += loss / DRAWS
                chance = target[te, :, 1]
                predictions[name][te, :, 2] += (
                    0.5 + np.sign(p[:, :, 1] - 0.5) * (chance - 0.5)
                ) / DRAWS
                for k in (0, 1):
                    for vote in (0, 1):
                        retained[name][te, k, vote] += top_half(p[:, k, vote]) / DRAWS
    return target, predictions, retained


def analysis(rows, gram):
    target, results, retained = collect(rows, gram)
    b = bands_for([r["group"] for r in rows])
    out = {}
    comparisons = [
        ("model_human", a)
        for a in (
            "model_phyjudge",
            "model_qwen",
            "phyjudge",
            "model_shuffled",
            "shift",
            "calibrated",
            "average",
        )
    ]
    comparisons += [
        ("features_human", a)
        for a in (
            "features_phyjudge",
            "features_qwen",
            "phyjudge",
            "shift",
            "calibrated",
        )
    ]
    comparisons += [
        ("all_human", a)
        for a in (
            "all_phyjudge",
            "all_qwen",
            "all_codex",
            "phyjudge",
            "all_shuffled",
            "shift",
            "calibrated",
            "average",
        )
    ]
    comparisons += [("calibrated", "phyjudge"), ("shift", "phyjudge")]
    for k, axis in enumerate(AXES[:2]):
        mean = {}
        kept = {}
        metrics = ["ordinal_mse", "binary_brier", "binary_accuracy"]
        for name, v in results.items():
            vals = dict(zip(metrics, v[:, k].mean(axis=0).round(5)))
            for j, track in enumerate(["retained_rating", "bit_retained_rating"]):
                weights = retained[name][:, k, j]
                y = weights * target[:, k, 0]
                score = y.sum() / weights.sum()
                kept[(name, track)] = (score, (b @ y) / (b @ weights))
                vals[track] = round(float(score), 5)
            mean[name] = vals
        out[axis] = {"mean": mean}
        for lhs, rhs in comparisons:
            d = results[lhs][:, k] - results[rhs][:, k]
            effect = {name: interval(b, v) for name, v in zip(metrics, d.T)}
            for track in ["retained_rating", "bit_retained_rating"]:
                delta = kept[lhs, track][0] - kept[rhs, track][0]
                vals = kept[lhs, track][1] - kept[rhs, track][1]
                effect[track] = pack(delta, vals)
            out[axis][lhs + "_minus_" + rhs] = effect
    return out
