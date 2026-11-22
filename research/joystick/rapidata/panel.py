"""Exact expected loss of querying a few judges on a previously unseen pair."""

import json

import numpy as np
from scipy.stats import hypergeom

from prior import ROOT, data


def outcomes(d, k, time):
    total_n = d["n"]
    count = d["count"]
    if time:
        # Sample the added votes from the earliest timestamp block, and score
        # them only against later blocks, for pairs independently re-rated.
        early = [np.array(v["vote_dates"]) == min(v["vote_dates"]) for v in d["raw"]]
        n = np.array([t.sum() for t in early])
        a = np.array(
            [
                ((np.array(list(v["votes"])) == "A") & t).sum()
                for v, t in zip(d["raw"], early)
            ]
        )
        ok = (total_n > n) & (n >= k)
    else:
        n = total_n
        a = count
        ok = n > k
    j = np.arange(k + 1)[None, :]
    pmf = hypergeom.pmf(j, n[:, None], a[:, None], k)
    pmf[~ok] = 0
    assert np.allclose(pmf[ok].sum(1), 1)
    frac = np.broadcast_to(j / k, pmf.shape)
    if time:
        labels = (count - a)[:, None] / np.maximum(1, (total_n - n)[:, None])
    else:
        labels = np.clip((a[:, None] - j) / np.maximum(1, (n - k)[:, None]), 0, 1)
    return ok, pmf, frac, labels


def loss(score, pmf, labels, prior):
    decide = np.sign(score - 0.5)
    change = np.abs(decide - np.sign(prior - 0.5)) * 0.5
    agree = 0.5 + decide * (labels - 0.5)
    brier = score * score + labels * (1 - 2 * score)
    return np.column_stack([(pmf * a).sum(1) for a in (agree, brier, change)])


def bootstrap(groups):
    unique, indices = np.unique(groups, return_inverse=True)
    n = len(unique)
    counts = np.random.default_rng(7334).multinomial(n, [1 / n] * n, size=5000)

    def summarize(x, keep):
        denom = np.bincount(indices[keep], minlength=n)
        num = np.bincount(indices[keep], weights=x[keep], minlength=n)
        bot = counts @ denom
        val = (counts @ num)[bot > 0] / bot[bot > 0]
        return {
            "mean": float(x[keep].mean()),
            "ci": np.quantile(val, [0.025, 0.975]).tolist(),
        }

    return summarize


def analysis(d, p, k, time):
    prior = p["prior"][:, None]
    valid, pmf, frac, labels = outcomes(d, k, time)
    weights = []
    for fold, probs in enumerate(p["inner_prior"]):
        ok = (p["folds"] != fold) & valid
        belief = probs[ok, None]
        diff = frac[ok] - belief
        w = ((labels[ok] - belief) * diff * pmf[ok]).sum() / (diff**2 * pmf[ok]).sum()
        weights.append(float(np.clip(w, 0, 1)))
    w = np.array(weights)[p["folds"], None]
    raw = {}
    for name, score in [
        ("prior", prior),
        ("panel", frac),
        ("updated", prior + w * (frac - prior)),
    ]:
        raw[name] = loss(score, pmf, labels, prior)
    delta = raw["updated"] - raw["prior"]
    summarize = bootstrap(d["group"])
    out = {"weights": weights, "subsets": {}}
    cases = {
        "all": valid,
        "near_even": valid & (np.abs(prior.ravel() - 0.5) <= 0.1),
        "confident": valid & (np.abs(prior.ravel() - 0.5) >= 0.25),
        "near_even_generators": valid & (np.abs(p["outer"][:, 1] - 0.5) <= 0.1),
        "large_panel": valid & (d["n"] > 5),
        "five_total": valid & (d["n"] == 5),
    }
    for name, ok in cases.items():
        if not ok.any():
            continue
        row = {"n": int(ok.sum()), "scenes": len(set(d["group"][ok]))}
        for method, vals in raw.items():
            row[method] = dict(
                zip(["agreement", "brier", "switch_rate"], vals[ok].mean(0).tolist())
            )
        row["agreement_gain"] = summarize(delta[:, 0], ok)
        row["brier_reduction"] = summarize(-delta[:, 1], ok)
        out["subsets"][name] = row
    return out


def main():
    d = data()
    p = np.load(ROOT / "priors.npz")
    assert np.array_equal(p["folds"], d["folds"])
    base = {}
    for j, name in enumerate(p["models"]):
        prob = p["outer"][:, j, None]
        a, b, _ = loss(prob, np.ones((len(prob), 1)), d["y"][:, None], prob).mean(0)
        base[str(name)] = {"agreement": float(a), "brier": float(b)}
    out = {"prior_candidates": base}
    for time in (False, True):
        for k in (1, 3, 5):
            key = f"{'later_batch' if time else 'random_vote'}_{k}"
            result = analysis(d, p, k, time)
            out[key] = result
            t = result["subsets"]["all"]
            print(
                key,
                t["n"],
                round(t["prior"]["agreement"], 3),
                round(t["updated"]["agreement"], 3),
                round(t["prior"]["brier"], 4),
                round(t["updated"]["brier"], 4),
                np.round(result["weights"], 2),
            )
    metadata = {
        "prior": p["outer"][:, 1],
        "inner_prior": p["inner"][:, :, 1],
        "outer": p["outer"],
        "folds": p["folds"],
    }
    out["metadata_only_3"] = analysis(d, metadata, 3, False)
    (ROOT / "panel.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
