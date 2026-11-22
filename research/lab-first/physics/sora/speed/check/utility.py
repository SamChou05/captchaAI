"""Measure what one further response teaches about a different, held-out vote."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import draw_boot

from consensus import EYE, PRIMARY, decision, interval, pace, ratio, screens


def fitted_basis(data, k):
    """Recover linear predictions at arbitrary count histograms from three vertices."""
    x = pace.matrix(data, "visual")
    n = len(x)
    votes = np.broadcast_to(EYE[:, None, None, :], (3, n, k, 3))
    y = np.zeros((3, n, 3))
    for f in np.unique(data["folds"]):
        train = data["folds"] != f
        y[:, ~train] = pace.fit(x, data["counts"], train, votes)
    return y.transpose(1, 0, 2)


def predict(data, h, k):
    # [item, histogram, candidate vote, response probability]
    prior = pace.crossfit(data, pace.matrix(data, "visual"))[0]
    base = fitted_basis(data, k)
    added = fitted_basis(data, k + 1)

    def known(queries, basis):
        return pace.simplex(np.einsum("hvc,icd->ihvd", queries, basis))

    key = EYE[h.argmax(1)]
    plus = known((h[:, None, :] + EYE) / (k + 1), added)
    duplicate = known((h + key)[:, None, :] / (k + 1), added)
    mask = (key[:, None, :] == EYE[None]).all(2)
    delta = (plus - duplicate)[:, mask]
    np.testing.assert_allclose(delta, 0, atol=1e-14)
    guesses = {
        "automatic": prior[:, None, None, :],
        "screen_fraction": h[None, :, None, :] / k,
        "screen": known(h[:, None, :] / k, base),
        "screen_plus_one": plus,
        "append_key": duplicate,
        "same_fraction_refit": known(h[:, None, :] / k, added),
    }
    # Compare matching the voted key with free, model-informed alternatives.
    one = fitted_basis(data, 1)
    guesses["one_no_screen"] = pace.simplex(one[:, None])
    guesses["key_no_screen"] = known(key[:, None, :], one)
    return guesses


def loss_after_screen(data, k, t, auto, subset, boot):
    freq = data["counts"]
    h, w, rem = screens(freq, k)
    use = h.max(1) >= t
    h = h[use]
    w = w[:, use]
    rem = rem[:, use]
    n = freq.sum(1)
    p = rem / (n - k)[:, None, None]
    candidate = w[:, :, None] * p
    target = (rem[:, :, None, :] - EYE) / (n - k - 1)[:, None, None, None]
    assert np.allclose(target.sum(-1), 1)
    assert np.all(target[candidate > 0] >= 0)
    key = EYE[h.argmax(1)]
    pass_vote = key[None, :, :]
    wrong = (1 - (decision(auto) @ key.T))[:, :, None]
    estimates = predict(data, h, k)
    # Names correspond to information available before and after the extra vote.
    weights = {
        "qualified": candidate,
        "matches_key": candidate * pass_vote,
        "disagrees_key": candidate * (1 - pass_vote),
        "automatic_miss": candidate * wrong,
        "automatic_miss_and_human_match": candidate * wrong * pass_vote,
        "common_12_plus": candidate * subset[:, None, None],
    }
    errors = {}
    for name, v in estimates.items():
        errors[name] = 1 + (v * v - 2 * v * target).sum(axis=-1)
    report = {}
    for arm, weight in weights.items():
        mass = weight.sum((1, 2))
        totals = {name: (value * weight).sum((1, 2)) for name, value in errors.items()}
        score = {name: float(v.sum() / mass.sum()) for name, v in totals.items()}
        out = {"expected_episodes": float(mass.sum()), "brier": score, "gain": {}}
        for comparison, old, new in [
            ("screen_gain", "automatic", "screen"),
            ("extra_vote_gain", "screen", "screen_plus_one"),
            ("vs_appending_key", "append_key", "screen_plus_one"),
            ("single_without_screen", "automatic", "one_no_screen"),
            ("single_vs_known_key", "key_no_screen", "one_no_screen"),
        ]:
            delta = totals[old] - totals[new]
            ci = interval(ratio(boot @ delta, boot @ mass))
            out["gain"][comparison] = [float(delta.sum() / mass.sum()), *ci]
        report[arm] = out
    return report


def main():
    root = Path(__file__).resolve().parents[1]
    d = dict(np.load(root / "dataset.npz"))
    n = d["counts"].sum(1)
    auto = pace.crossfit(d, pace.matrix(d, "visual"))[0]
    boot = draw_boot(d, 5000)
    report = {}
    for k, t in sorted(PRIMARY):
        mask = n >= k + 2
        part = {
            key: (value[mask] if key != "names" else value) for key, value in d.items()
        }
        selected = loss_after_screen(
            part, k, t, auto[mask], n[mask] >= 12, boot[:, mask]
        )
        report[f"{t}_of_{k}"] = {"eligible": int(mask.sum()), **selected}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
