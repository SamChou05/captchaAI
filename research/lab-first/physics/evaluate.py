"""Estimate the marginal value of votes for choosing a seed on new prompts."""

import json
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

DRAWS = 200
BOOT = 5000
BASE = [
    "wmreward",
    "wm_min",
    "wm_sparse",
    "movement",
    "speed",
    "changed",
    "spread",
    "jitter",
    "codex_mean",
]
REF = [
    "ref_rgb",
    "ref_motion",
    "ref_norm",
    "ref_cos",
    "ref_spatial_iou",
    "ref_temporal_iou",
    "ref_latent",
    "ref_latent_motion",
]
FOUR = ["wmreward", "peak", "kling_motion", "codex_mean"]
EXTENDED = BASE + REF + ["peak", "kling_visual", "kling_motion", "kling_text"]
PRIOR_POOL = FOUR + [
    "kling_visual",
    "kling_text",
    "ref_latent",
    "ref_latent_motion",
    "ref_cos",
    "ref_rgb",
    "ref_spatial_iou",
    "ref_temporal_iou",
]


def folds(rows):
    group = np.array([r["prompt"] for r in rows])
    ids = np.unique(group)
    rng = np.random.default_rng(67491)
    rng.shuffle(ids)
    mapping = {k: i % 5 for i, k in enumerate(ids)}
    fold = np.array([mapping[x] for x in group])
    splits = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(5)]
    assert all(not set(group[tr]).intersection(group[te]) for tr, te in splits)
    return group, splits


def bootstrap(group):
    ids, inv = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(67492)
    mult = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=BOOT)
    w = mult[:, inv].astype(float)
    w /= w.sum(axis=1, keepdims=True)

    def summarize(values):
        if values.ndim > 1:
            values = values.mean(axis=0)
        lo, hi = np.quantile(w @ values, [0.025, 0.975])
        return [round(100 * float(v), 4) for v in (values.mean(), lo, hi)]

    return summarize


def independent_outcome(rows, target):
    scores = []
    for row in rows:
        assert row["anchor"] not in [v[0] for v in row[target]]
        values = np.array([v[1:] for v in row[target]])
        scores.append((values[:, :, 0] / values.sum(axis=2)).mean(axis=0))
    return np.array(scores)


def matrix(rows, cols):
    return np.array([[r["features"][k] for k in cols] for r in rows])


def score(y, decision):
    return y.mean(axis=1) + 0.5 * (y[:, 0] - y[:, 1]) * decision


def probes(rows):
    """Separate draws for the one-vote and two-sided collection plans."""
    rng = np.random.default_rng(67493)
    n = len(rows)
    counts = np.array([r["input"] for r in rows])
    wins, losses = counts[:, :, 0], counts[:, :, 1]
    sides = rng.integers(2, size=(DRAWS, n))
    orientation = 1.0 - 2.0 * sides

    def one_side(x):
        return orientation * np.take_along_axis(
            np.broadcast_to(x, (DRAWS, n, 2)), sides[..., None], axis=2
        ).squeeze(2)

    p = {}
    for k in (1, 3, 5):
        sample = (
            rng.hypergeometric(wins, losses, k, size=(DRAWS, n, 2)).astype(float) / k
        )
        p[f"human_{2 * k}"] = sample[:, :, 0] - sample[:, :, 1]
        if k == 1:
            p["human_1"] = one_side(2 * sample - 1)
    for teacher in ["codex", "kling", "peak"]:
        x = np.array([r["anchor_" + teacher] for r in rows])
        # A tied synthetic comparison supplies zero signed evidence.
        p[teacher + "_1"] = one_side(x)
        p[teacher + "_2"] = np.broadcast_to((x[:, 0] - x[:, 1]) / 2, (DRAWS, n))
    return p


@lru_cache(maxsize=None)
def sign_of_sample(k, a, b, c, d):
    """Exact expectation of the winner sign under k votes per matchup."""
    p = 0
    for x in range(k + 1):
        num_a = comb(a, x) * comb(b, k - x)
        for y in range(k + 1):
            num_b = comb(c, y) * comb(d, k - y)
            p += int(np.sign(x - y)) * num_a * num_b
    return p / (comb(a + b, k) * comb(c + d, k))


def exact_choice(input_counts):
    (a, b), (c, d) = input_counts
    return {
        "human_1": a / (a + b) - c / (c + d),
        "human_2": sign_of_sample(1, a, b, c, d),
        "human_6": sign_of_sample(3, a, b, c, d),
        "human_10": sign_of_sample(5, a, b, c, d),
        "human_all": np.sign(a * d - b * c),
    }


def ridge(x, y, train, test, positive=False):
    z = x / np.maximum(1e-12, np.sqrt((x[train] ** 2).mean(axis=0)))
    n = x.shape[1]
    if positive:
        betas = nnls(
            np.vstack((z[train], np.sqrt(10) * np.eye(n))), np.r_[y[train], np.zeros(n)]
        )[0]
    else:
        betas = np.linalg.solve(
            z[train].T @ z[train] + 10 * np.eye(n), z[train].T @ y[train]
        )
    return z[test] @ betas


def blend(rows, y, p, splits, method):
    n = len(rows)
    margin = y[:, 0] - y[:, 1]
    cols = {
        "no_reference": BASE,
        "with_reference": BASE + REF,
        "four": FOUR,
        "extended": EXTENDED,
        "best_single": PRIOR_POOL,
    }
    features = matrix(rows, cols[method])
    positive = method == "best_single"
    priors = []
    original = np.zeros(n)
    after = {k: np.zeros((DRAWS, n)) for k in p}
    for tr, te in splits:
        x = features
        if positive:
            ix = np.argmax((margin[tr, None] * np.sign(x[tr])).mean(axis=0))
            x = np.sign(x[:, [ix]])
            priors.append(cols[method][ix])
        original[te] = ridge(x, margin, tr, te, positive)
        for k, taps in p.items():
            repeat = k in ["codex_2", "kling_2", "peak_2"]
            for j, v in enumerate(taps[:1] if repeat else taps):
                updated = ridge(np.column_stack((x, v)), margin, tr, te, positive)
                if repeat:
                    after[k][:, te] = updated
                else:
                    after[k][j, te] = updated
    return (
        priors,
        score(y, np.sign(original)),
        {k: score(y, np.sign(a)) for k, a in after.items()},
    )


def transfer(rows, y, p, group, splits, cols, bands):
    rng = np.random.default_rng(67494)
    x = matrix(rows, cols)
    teacher = {k: v for k, v in p.items() if k.endswith("_2")}
    predicted = {k: np.zeros((DRAWS, len(rows))) for k in teacher}
    for tr, te in splits:
        gr = np.unique(group[tr])
        candidates = {k: tr[group[tr] == k] for k in gr}
        for j in range(DRAWS):
            prompts = rng.choice(gr, 32, replace=False)
            fit = np.array([rng.choice(candidates[k]) for k in prompts])
            for k, labels in teacher.items():
                pred = ridge(x, labels[j], fit, te)
                predicted[k][j, te] = np.sign(pred)
    wins = {k: score(y, s) for k, s in predicted.items()}
    return {
        "wins": {k: bands(v) for k, v in wins.items()},
        "human_minus": {
            k: bands(wins["human_2"] - v) for k, v in wins.items() if k != "human_2"
        },
    }


def study(rows):
    p = probes(rows)
    group, splits = folds(rows)
    bands = bootstrap(group)
    exact = [exact_choice(r["input"]) for r in rows]
    assert np.allclose([x["human_1"] for x in exact], [x["human_2"] for x in exact])
    result = {
        "n": len(rows),
        "groups": len(set(group)),
        "scenes": len({r["scene"] for r in rows}),
        "models": len({r["model"] for r in rows}),
    }
    conflict = (
        matrix(rows, ["codex_mean"])[:, 0] * matrix(rows, ["wmreward"])[:, 0]
    ) < 0
    challenge_bands = bootstrap(group[conflict])
    result["disagree_cases"] = int(conflict.sum())
    for target in ("blind", "referenced"):
        y = independent_outcome(rows, target)
        auto = {
            k: score(y, np.sign(matrix(rows, [k])[:, 0])) for k in rows[0]["features"]
        }
        draws = {k: score(y, np.array([d[k] for d in exact])) for k in exact[0]}
        ref = score(y, 0)
        arms = {
            "random": bands(ref),
            "single_signal": {k: bands(x) for k, x in auto.items()},
            "standalone": {
                k: {"win": bands(x), "gain": bands(x - ref)} for k, x in draws.items()
            },
        }
        arms["augmented"] = {}
        for method in (
            "no_reference",
            "with_reference",
            "four",
            "extended",
            "best_single",
        ):
            priors, prior, aug = blend(rows, y, p, splits, method)
            addition = {
                "baseline": bands(prior),
                "prior_names": priors,
                "gain": {k: bands(v - prior) for k, v in aug.items()},
            }
            addition["human_vs_synthetic"] = {
                k: bands(aug["human_" + k[-1]] - v)
                for k, v in aug.items()
                if not k.startswith("human")
            }
            addition["disagree_gain"] = {
                k: challenge_bands((v - prior)[:, conflict])
                for k, v in aug.items()
                if k.startswith("human")
            }
            arms["augmented"][method] = addition
        arms["transfer"] = {}
        for method, cols in [
            ("no_reference", BASE),
            ("with_reference", BASE + REF),
            ("four", FOUR),
        ]:
            arms["transfer"][method] = transfer(rows, y, p, group, splits, cols, bands)
        result[target] = arms
    return result


if __name__ == "__main__":
    data = json.loads(Path("records.json").read_text())
    Path("results.json").write_text(json.dumps(study(data), indent=2) + "\n")
