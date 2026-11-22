"""One actual first menu click, transferred from tree tests to prototype users."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

raw = pd.read_csv("tree-results.csv")
prior = pd.read_csv("codex-prior.csv", index_col="task") / 100
assert np.allclose(prior.sum(axis=1), 1)
assert raw.groupby(["variant", "respondent"]).size().eq(10).all()
root = np.array(
    [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
)  # designer's successful branch, zero-based
ideal = np.eye(8)[root]
tree = raw.variant.isin(["TP", "TC", "TO"])
cold = raw.taskOrder == raw.groupby(["variant", "respondent"]).taskOrder.transform(
    "min"
)


def counts(rows):
    tab = pd.crosstab(rows.task, rows.firstClickName)
    return tab.reindex(
        index=prior.index, columns=prior.columns, fill_value=0
    ).to_numpy()


def frequencies(n):
    return n / n.sum(axis=1, keepdims=True)


def calibrate(donors, exclude=None):
    # Fit menu-specific biases, confidence and propensity to choose the known
    # correct root on the nine OTHER prompts. 1 percentage point smoothing.
    log = np.log(prior.to_numpy() + 0.01)
    labels = frequencies(donors)
    result = np.zeros_like(labels)
    for task in range(10):
        keep = np.arange(10) != task
        if exclude is not None:
            keep[exclude] = False

        def predict(param):
            return log_softmax(
                log * (1 + param[0]) + ideal * param[1] + param[2:], axis=-1
            )

        def loss(param, keep=keep):
            return -(labels[keep] * predict(param)[keep]).sum() + 0.2 * (param @ param)

        fit = minimize(loss, np.zeros(10), method="BFGS")
        assert fit.success
        result[task] = np.exp(predict(fit.x)[task])
    return result


def evaluate(base, supply, recipients, k, strength):
    # Expected multiclass and correct-branch binary Brier scores. Integrate
    # over k draws without replacement from the actual donors for each task.
    n = supply.sum(axis=1)
    assert np.all(n >= k)
    q = frequencies(supply)
    target = frequencies(recipients)
    mean = (base * strength + q * k) / (strength + k)
    variance = (
        k
        * ((n - k) / np.maximum(n - 1, 1))[:, None]
        * q
        * (1 - q)
        / (strength + k) ** 2
    )
    errors = mean**2 - 2 * mean * target + target + variance
    return np.stack([errors.sum(axis=1), errors[np.arange(10), root]], axis=-1)


def test(supply, recipients, base):
    draws = np.random.default_rng(17).integers(10, size=(10000, 10))
    baseline = evaluate(base, supply, recipients, 0, 5)
    results = {}
    for strength, k in [
        (5, 0),
        (0, 1),
        (5, 1),
        (5, 4),
        (5, 8),
        (5, 16),
        (2, 1),
        (10, 1),
    ]:
        if min(supply.sum(axis=1)) < k:
            continue
        scores = evaluate(base, supply, recipients, k, strength)
        gain = baseline - scores
        key = f"{k} taps, prior weight {strength}"
        results[key] = {
            "brier": scores.mean(axis=0).tolist(),
            "improvement_ci": np.quantile(
                gain[draws].mean(axis=1), [0.025, 0.975], axis=0
            ).T.tolist(),
            "tasks_improved": (gain > 0).sum(axis=0).tolist(),
        }
    return results


def main():
    donors = counts(raw[tree])
    first = counts(raw[tree & cold])
    users = counts(raw[~tree])
    calibrated = calibrate(donors)
    first_calibration = calibrate(first)
    results = {
        "units": ["multiclass Brier", "correct root Brier"],
        "base": prior.to_numpy().tolist(),
        "calibrated": calibrated.tolist(),
        "donors": donors.tolist(),
        "fresh_donors": first.tolist(),
        "recipients": users.tolist(),
    }
    for name, supply, target in [
        ("all", donors, users),
        ("first", first, users),
        ("first_both", first, counts(raw[~tree & cold])),
    ]:
        for label, base in [
            ("calibrated", calibrated),
            ("fresh_calibration", first_calibration),
            ("codex", prior.to_numpy()),
        ]:
            results[name + "_" + label] = test(supply, target, base)
    Path("navigation.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(first.sum(axis=1), donors.sum(), users.sum())
    for arm in (
        "all_codex",
        "all_calibrated",
        "first_calibrated",
        "first_both_calibrated",
    ):
        for k, v in list(results[arm].items())[:5]:
            print(arm, k, np.round(v["brier"], 4), np.round(v["improvement_ci"][0], 4))


if __name__ == "__main__":
    main()
