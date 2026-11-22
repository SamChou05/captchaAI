"""Calibrate a fixed historical ranker's rejection threshold to a positive-vote loss cap."""

import json, sys
import numpy as np
from scipy.special import expit
from helpers import moments, probes, draw_boot
from sora import REPS

CAP = 0.3


def threshold(rank, weights, test, cap=CAP):
    """Reject the low end, sharing ties when the exact threshold is ambiguous."""
    total = weights.sum()
    if total <= 1e-9:
        weights = np.ones_like(weights)
        total = len(weights)
    order = np.argsort(rank)
    j = np.searchsorted(np.cumsum(weights[order]), cap * total)
    cut = rank[order[j]]
    w = weights[rank == cut].sum()
    fraction = np.clip((cap * total - weights[rank < cut].sum()) / w, 0, 1)
    return (test < cut).astype(float) + fraction * (test == cut)


def shift(rank, v, tr, te):
    z = (rank - rank[tr].mean()) / max(rank[tr].std(), 1e-8)
    slope = (z[tr] * v[tr]).sum() / (10 + np.square(z[tr]).sum())
    return np.clip(v[tr].mean() + z[te] * slope, 0, 1)


def decisions(d, h):
    assert np.array_equal(d["ids"], h["ids"])
    rank = h["both_joint"]
    all_votes = moments(d)[1]
    hint = probes(d, draws=REPS)[0][:, :, 0]
    s = dict(zip(d["rating_names"], d["ratings"].T))
    assert np.all(s["phyprobe"] < 1)
    auto = {
        "historical": h["positive_history"],
        "soft_history": h["soft_history"],
        "qwen": h["qwen_positive"],
        "codex": (s["codex_full"] >= 4).astype(float),
        "soft_codex": (s["codex_full"] - 1) / 4,
        "ppe": expit(s["ppe"]),
        "phyprobe": (1 + s["phyprobe"]).clip(0, 1),
        "uniform": np.full(len(rank), 0.4),
    }
    auto["ensemble"] = np.mean(
        [auto[k] for k in ["historical", "qwen", "codex", "ppe", "phyprobe"]], axis=0
    )
    results = {}
    probabilities = {}
    for f in np.unique(d["folds"]):
        test = d["folds"] == f
        pool = np.flatnonzero(~test)
        for rep in range(REPS):
            tr = np.random.default_rng(8875 + 4000 * f + rep).permutation(pool)[:128]
            labels = dict(
                auto, one_vote=(hint[rep] >= 4).astype(float), all_votes=all_votes
            )
            for k, v in labels.items():
                pred = shift(rank, v, tr, test)
                options = {
                    f"quantile/{k}": threshold(rank[tr], v[tr], rank[test]),
                    f"calibrated/{k}": threshold(rank[test], pred, rank[test]),
                }
                forecasts = {f"calibrated/{k}": pred}
                if k in auto:
                    options[f"direct/{k}"] = threshold(rank[test], v[test], rank[test])
                    forecasts[f"direct/{k}"] = v[test]
                for title, value in options.items():
                    if title not in results:
                        results[title] = np.zeros((REPS, len(rank)))
                    results[title][rep, test] = value
                for title, value in forecasts.items():
                    if title not in probabilities:
                        probabilities[title] = np.zeros((REPS, len(rank)))
                    probabilities[title][rep, test] = value
    return results, probabilities


def stats(reject, w, true):
    good = w * true
    bad = w * (1 - true)
    rate = good @ reject.T / good.sum(1, keepdims=True)
    residual = rate - CAP
    bad_rate = bad @ reject.T / bad.sum(1, keepdims=True)
    return dict(
        good_rejected=rate.mean(1),
        abs_target_gap=np.abs(residual).mean(1),
        bad_rejected=bad_rate.mean(1),
    )


def run(d, h):
    decisions_by_method, p = decisions(d, h)
    true = moments(d)[1]
    w = np.vstack([np.ones(len(true)), draw_boot(d, 2000)])
    measurements = {}
    for k, dropped in decisions_by_method.items():
        m = stats(dropped, w, true)
        if k in p:
            err = np.square(p[k] - true)
            m["positive_rate_mse"] = (w @ err.mean(0)) / w.sum(1)
        measurements[k] = m
    output = {
        "point": {k: {s: v[0] for s, v in m.items()} for k, m in measurements.items()}
    }
    for human in ["quantile/one_vote", "calibrated/one_vote"]:
        deltas = {}
        for name, res in measurements.items():
            report = {}
            for stat in ["abs_target_gap", "positive_rate_mse"]:
                if stat in res and stat in measurements[human]:
                    diff = res[stat] - measurements[human][stat]
                    report[stat] = [diff[0], *np.quantile(diff[1:], [0.025, 0.975])]
            deltas[name] = report
        output[human + "_improvement"] = deltas
    return output


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    h = dict(np.load("history.npz"))
    print(json.dumps(run(d, h), indent=2, allow_nan=False))
