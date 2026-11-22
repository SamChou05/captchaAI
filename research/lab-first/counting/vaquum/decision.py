"""Choose a phrase by expected slider rating after seeing a single new rating."""

import sys

import numpy as np

from cutoff import switching
from models import count_judgments, image_features, learn, predict, save


def calc():
    d, votes, vlm, features = image_features()
    n = len(d["count"])
    q = ["a few", "many"]
    cq = count_judgments(d["count"])
    result = []
    for i in range(n):
        # Exclude *all* reviewers of either option plus the whole noun.
        group = np.concatenate([u[j == i] for j, u, t in (votes[s] for s in q)])
        assert len(group) == len(set(group))
        responses = {}
        summary = {}
        for s in q:
            j, u, y = votes[s]
            train = (d["object"][j] != d["object"][i]) & ~np.isin(u, group)
            responses[s] = y[j == i]
            x = features["rich"]
            coef = learn(x[j[train]], y[train])
            p = predict(x, coef)
            err = y[train] - p[j[train]]
            weights = np.bincount(j[train], minlength=n)
            total = np.bincount(j[train], weights=err, minlength=n)
            squares = np.bincount(j[train], weights=err**2, minlength=n)
            summary[s] = (p, weights, total, squares)
        p, nn, x, xx = summary["many"]
        f, nf, z, _zz = summary["a few"]
        keep = (nn >= 2) & (nf > 0)
        # Estimate relevance of one observed many rating for the latent
        # difference many minus a few. Use only distinct people for own-word
        # covariance, and different users supplied the alternative phrase.
        signal = (x[keep] ** 2 - xx[keep]) / (nn[keep] * (nn[keep] - 1))
        cross = (x[keep] / nn[keep]) * (z[keep] / nf[keep])
        w = (signal - cross).sum() / (xx[keep] / nn[keep]).sum()
        w = float(np.clip(w, 0, 2))
        new = responses["many"]
        target_many = (new.sum() - new) / (len(new) - 1)
        target_few = responses["a few"].mean()
        threshold = switching(
            d["count"][keep],
            (f + z / np.maximum(nf, 1) - p - x / np.maximum(nn, 1))[keep],
        )
        delta = p[i] - f[i]
        old = delta >= 0
        updated = delta + w * (new - p[i]) >= 0
        fake = delta + w * (vlm["many"][i] - p[i]) >= 0
        choices = {
            "always_many": True,
            "count_qwen": cq["many"][i] >= cq["a few"][i],
            "raw_vlm": vlm["many"][i] >= vlm["a few"][i],
            "count_only": d["count"][i] >= threshold,
            "rich": old,
            "real": updated,
            "synthetic": fake,
        }
        row = {
            k: np.mean(np.where(v, target_many, target_few)) for k, v in choices.items()
        }
        row.update({"flips": np.mean(updated != old), "weight": w})
        result.append(row)
    return d, {k: np.array([t[k] for t in result]) for k in result[0]}


def scores(d, values, mask):
    labels, group = np.unique(d["object"][mask], return_inverse=True)
    k = len(labels)
    b = np.random.default_rng(967).multinomial(k, np.ones(k) / k, 5000)
    div = b @ np.bincount(group)

    def delta(a, c):
        d = (values[a] - values[c])[mask]
        scores = (b @ np.bincount(group, weights=d)) / div
        return {"point": d.mean(), "ci95": np.quantile(scores, [0.025, 0.975]).tolist()}

    pairs = [
        ("real", "rich"),
        ("real", "count_only"),
        ("real", "synthetic"),
        ("rich", "count_only"),
        ("count_only", "count_qwen"),
    ]
    return {
        "images": int(mask.sum()),
        "mean": {k: z[mask].mean() for k, z in values.items()},
        "difference": {k + " minus " + c: delta(k, c) for k, c in pairs},
    }


def main():
    d, v = calc()
    return {
        k: scores(d, v, mask)
        for k, mask in [
            ("all", d["count"] > 0),
            ("small", d["count"] <= 15),
            ("fsc", d["dataset"] == "fsc"),
            ("tqa", d["dataset"] == "tqa"),
        ]
    }


if __name__ == "__main__":
    res = main()
    save("decision.json", res, "--check" in sys.argv)
    print(res["all"])
