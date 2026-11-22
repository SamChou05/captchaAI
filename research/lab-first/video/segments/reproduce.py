"""Print original 2-second clip evaluation estimates from de-identified measurements."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom


def interval(difference, groups=None):
    """Return point estimate and 95% limits, bootstrapping entire sources/prompts."""
    if groups is None:
        n = len(difference)  # FETV has one row per prompt
        weights = np.random.default_rng(798).multinomial(
            n, np.full(n, 1 / n), size=3000
        )
        draws = weights @ difference / n
    else:
        _, groups = np.unique(groups, return_inverse=True)
        sizes = np.bincount(groups)
        totals = np.stack(
            [np.bincount(groups, weights=c) for c in difference.T], axis=1
        )
        idx = np.random.default_rng(876).integers(len(sizes), size=(3000, len(sizes)))
        draws = totals[idx].sum(1) / sizes[idx].sum(1)[:, None]
    return np.stack(
        [difference.mean(0), *np.quantile(draws, [0.025, 0.975], axis=0)], axis=-1
    ).tolist()


def score(prob, target):
    brier = prob**2 + target * (1 - 2 * prob)
    agreement = 0.5 + np.sign(prob - 0.5) * (target - 0.5)
    return np.stack([brier, agreement], axis=-1)


def ballot(data, k, early=False):
    prob = data["prior"][:, None]
    prefix = "early_" if early else ""
    yes, n = data[prefix + "yes"][:, None], data[prefix + "total"][:, None]
    draws = np.arange(k + 1)
    mass = hypergeom.pmf(draws, n, yes, k)
    assert np.allclose(mass.sum(1), 1)
    posterior = prob + data[f"weight{k}"][:, None] * (draws / k - prob)
    if early:
        target = (data["yes"] / data["total"])[:, None]
    else:
        target = (yes - draws) / (n - k)
    return (mass[:, :, None] * score(posterior, target)).sum(1)


def selection(data):
    """Update the predicted cleanest output, then choose between it and the runner-up."""
    first, second = data["winner"], data["runner"]
    prob, total, yes = data["prior"], data["total"], data["yes"]
    assert np.all(data["group"][first] == data["group"][second])
    assert np.all(prob[first] <= prob[second])
    assert np.array_equal(data["joint"].sum((1, 2)), total[first])
    assert np.array_equal(data["joint"][:, 1].sum(1), yes[first])
    names = [
        "clean_prior",
        "clean_change_own_only",
        "clean_change_both",
        "brier_change_own",
        "brier_change_other",
        "mse_change_gap",
    ]
    estimates = np.zeros((len(first), len(names)))
    for row, (i, j) in enumerate(zip(first, second)):
        weights = data["shared_weights"][data["fold"][i]]
        for (vote, runner_vote), count in np.ndenumerate(data["joint"][row]):
            if count == 0:
                continue
            # runner_vote=2 means the queried worker never rated the runner-up.
            own = (yes[i] - vote) / (total[i] - 1)
            other = (yes[j] - (runner_vote == 1)) / (total[j] - (runner_vote != 2))
            offset = vote - prob[i]
            solo = prob[i] + data["weight1"][i] * offset
            u, v = np.clip(prob[[i, j]] + weights * offset, 0, 1)
            delta = own - other
            estimates[row] += (
                count
                / total[i]
                * np.array(
                    [
                        1 - own,
                        delta * (solo > prob[j]),
                        delta * (u > v),
                        (u - own) ** 2 - (prob[i] - own) ** 2,
                        (v - other) ** 2 - (prob[j] - other) ** 2,
                        (u - v - delta) ** 2 - (prob[i] - prob[j] - delta) ** 2,
                    ]
                )
            )
    bands = interval(estimates, data["group"][first])
    return dict(groups=len(first), **dict(zip(names, bands)))


def vsr(data):
    prob, groups = data["prior"], data["group"]
    target = data["yes"] / data["total"]
    before = score(prob, target)
    hard, broad, focus = np.zeros((3, len(groups)), dtype=bool)
    for fold in range(5):
        rows = np.flatnonzero(data["fold"] == fold)
        rank = rows[np.argsort(abs(prob[rows] - 0.5))]
        hard[rank[: len(rows) // 2]] = True
        budget = len(rows) // 3
        broad[rank[: 3 * budget]] = True
        focus[rank[:budget]] = True

    def compare(left, right, mask=slice(None)):
        left, right = left[mask], right[mask]
        return {
            "first": left.mean(0).tolist(),
            "second": right.mean(0).tolist(),
            "second_minus_first": interval(right - left, groups[mask]),
        }

    results = {
        "items": len(prob),
        "sources": len(np.unique(groups)),
        "probes_and_targets": int(data["total"].sum()),
        "metrics": ["brier", "agreement"],
    }
    one, three = ballot(data, 1), ballot(data, 3)
    for k, after in [("1", one), ("3", three)]:
        results[k] = {
            "all": compare(before, after),
            "hard": compare(before, after, hard),
        }
    wide = np.where(broad[:, None], one, before)
    deep = np.where(focus[:, None], three, before)
    results["budget"] = {
        "taps": int(broad.sum()),
        "one_vs_three": compare(wide, deep),
        "none_vs_three": compare(before, deep),
    }
    results["earlier_ballot"] = compare(before, ballot(data, 1, early=True))
    results["selection"] = selection(data)
    if "whole" in data:
        results["whole_vs_local"] = compare(
            score(data["whole"], target), score(data["local"], target)
        )
    if "qwen" in data:
        results["qwen"] = score(data["qwen"], target).mean(0).tolist()
        results["metrics_only"] = score(data["both"], target).mean(0).tolist()
        metrics_only = dict(data, prior=data["both"], weight1=data["metrics_weight1"])
        results["metrics_plus_one"] = compare(
            score(data["both"], target), ballot(metrics_only, 1)
        )
    return results


def fetv(losses, transfer):
    result = {
        "prompts": len(losses["all"]),
        "metrics": ["MAE", "MSE", "Brier_severe", "agreement_severe"],
    }
    result["scores"] = {k: x.mean(0).tolist() for k, x in losses.items()}
    for new, prior in [
        ("tap5", "all"),
        ("tap2", "all"),
        ("flow_tap5", "flow_and_identity"),
        ("flow_tap2", "flow_and_identity"),
    ]:
        result[f"{new}_minus_{prior}"] = interval(losses[new] - losses[prior])
    result["transfer_MAE"] = {k: float(x.mean()) for k, x in transfer.items()}
    for prior in ["identity32", "plus32auto", "plus32expert_auto"]:
        result["transfer_human_minus_" + prior] = interval(
            transfer["plus32human"] - transfer[prior]
        )
    return result


def main():
    with np.load(Path(__file__).with_name("measurements.npz")) as data:

        def part(prefix):
            return {k[len(prefix) :]: data[k] for k in data if k.startswith(prefix)}

        return {
            "vsr_timing": {
                "suites": int(data["timing_suites"]),
                "seconds_per_item_min_q1_median_q3_max": data[
                    "timing_quantiles"
                ].tolist(),
            },
            "vsr_metrics": vsr(part("metrics_")),
            "vsr_vlm": vsr(part("vlm_")),
            "fetv": fetv(part("fetv_"), part("transfer_")),
        }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
