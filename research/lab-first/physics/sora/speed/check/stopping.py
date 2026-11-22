"""Check common-length prefixes and model assumptions about future fresh votes."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import draw_boot

from consensus import (
    EYE,
    PRIMARY,
    automated,
    decision,
    interval,
    overall,
    ratio,
    screens,
    summary,
)
from utility import loss_after_screen


def match_report(joint, model, boot):
    mass = joint.sum((1, 2))
    diag = np.trace(joint, axis1=1, axis2=2)
    support = joint.sum(2)
    simultaneous = support[:, :, None] * decision(model)[:, None, :]
    hit = np.trace(simultaneous, axis1=1, axis2=2)
    return {
        "accepted": float(mass.sum()),
        "by_key": support.sum(0).tolist(),
        "human": summary(joint),
        "visual": summary(simultaneous),
        "human_ci": interval(ratio(boot @ diag, boot @ mass)),
        "gap_ci": interval(ratio(boot @ (diag - hit), boot @ mass)),
    }


def prefix_study(d, listed, model, boot):
    votes = EYE[listed]
    fixed = votes.sum(1).astype(int)
    first = votes[:, :4].sum(1)
    out = {"pair": overall(fixed)}
    order = {}
    for k in (4, 5):
        hall, weights, _ = screens(d["counts"], k)
        chance = weights[:, hall.max(1) == k].sum(1)
        unanimous = int(np.sum(votes[:, :k].sum(1).max(1) == k))
        mass = np.array([1.0])
        for probability in chance:
            mass = np.convolve(mass, [1 - probability, probability])
        order[k] = {
            "listed_unanimous": unanimous,
            "uniform_permutation_expected": float(chance.sum()),
            "independent_permutations_lower_tail": float(mass[: unanimous + 1].sum()),
        }
    out["ordering_check"] = order
    h, w, p = screens(fixed, 4)
    for threshold in (3, 4):
        key = EYE[first.argmax(1)] * (first.max(1) >= threshold)[:, None]
        joint = key[:, :, None] * votes[:, None, 4]
        out[f"listed_{threshold}_of_4"] = match_report(joint, model, boot)
        eligible = w * (h.max(1) >= threshold)
        joint = np.einsum("ih,hk,ihc->ikc", eligible, EYE[h.argmax(1)], p)
        out[f"permute_{threshold}_of_4"] = match_report(joint, model, boot)
    # Exactly five records for everyone allows three to form a unanimous
    # key and two disjoint further responses for estimating marginal utility.
    a, b, r = screens(fixed, 3)
    joint = np.einsum("ih,hk,ihc->ikc", b * (a.max(1) == 3), EYE[a.argmax(1)], r / 2)
    out["permute_3_of_3"] = match_report(joint, model, boot)
    full = {**d, "counts": fixed}
    result = loss_after_screen(full, 3, 3, model, np.ones(len(fixed), bool), boot)
    out["utility_3_of_3"] = result["qualified"]
    return out


def log_beta(a):
    return gammaln(a).sum(-1) - gammaln(a.sum(-1))


def prior(counts):
    # Marginal likelihood of a panel under an iid categorical process
    # and a common Dirichlet distribution over item-specific probabilities.
    def loss(v):
        a = np.exp(v)
        return -np.mean(log_beta(a + counts) - log_beta(a))

    result = minimize(loss, np.zeros(3), method="L-BFGS-B", bounds=[(-5, 10)] * 3)
    assert result.success
    return np.exp(result.x)


def predictive(counts, folds):
    a = np.empty_like(counts, dtype=float)
    for f in np.unique(folds):
        a[folds == f] = prior(counts[folds != f])
    post = a + counts
    result = {"mean_fitted_alpha": a.mean(0).tolist()}
    for k, t in sorted(PRIMARY):
        h, _, _ = screens(counts, k)
        log_factor = gammaln(k + 1) - gammaln(h + 1).sum(1)
        forecasts = {}
        for label, alpha in [("fitted", post), ("weak", counts + 0.5)]:
            updated = alpha[:, None, :] + h
            prob = np.exp(log_factor + log_beta(updated) - log_beta(alpha)[:, None])
            assert np.allclose(prob.sum(1), 1)
            fresh = updated / updated.sum(2, keepdims=True)
            w = prob * (h.max(1) >= t)
            joint = np.einsum("ih,hk,ihc->ikc", w, EYE[h.argmax(1)], fresh)
            forecasts[label] = {
                "human_match": summary(joint)["match"],
                "coverage": float(w.sum() / len(counts)),
            }
        result[f"{t}_of_{k}"] = forecasts
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    d = dict(np.load(root / "dataset.npz"))
    labels = dict(np.load(root / "labels.npz"))
    assert np.array_equal(d["ids"], labels["ids"]) and labels["prefix"].shape == (
        180,
        5,
    )
    model = automated(d)["visual"]
    p = prefix_study(d, labels["prefix"], model, draw_boot(d, 5000))
    print(
        json.dumps(
            {
                "first_five": p,
                "simulated_fresh_full": predictive(d["counts"], d["folds"]),
                "simulated_fresh_prefix": predictive(
                    EYE[labels["prefix"]].sum(1).astype(int), d["folds"]
                ),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
