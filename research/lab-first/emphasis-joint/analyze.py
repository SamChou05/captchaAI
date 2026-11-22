"""Exact expectations over distinct historical key writers and two subsequent listeners."""

import argparse
import json

import numpy as np


def losses(alpha, successes, population, k, agreed):
    """Brier loss of predicting the last listener before/after the penultimate vote."""
    mass, positive = alpha
    total = mass + k
    score = positive + k * agreed
    available = population - k
    hits = successes - k * agreed
    freq = hits / available

    def loss(q, frac):
        return q * q - 2 * q * frac + frac

    before = loss(score / total, freq)
    after = freq * loss((score + 1) / (total + 1), (hits - 1) / (available - 1))
    after += (1 - freq) * loss(score / (total + 1), hits / (available - 1))
    return before, after


def split(d, k, screen):
    c = d["counts"]
    n = c.sum(axis=1)
    i = np.arange(len(n))
    labels = np.arange(6)
    intended = d["target"]
    agreed = labels == intended[:, None]
    mass = d["lab"].sum(axis=1)
    weights = np.ones((len(n), 6))
    for t in range(k):
        weights *= np.maximum(c[:, :6] - t, 0) / (n - t)[:, None]
    if not k:
        weights *= agreed
    logits = d["blind"][:, :6].copy()
    if screen == "disagree":
        weights[i, d["whi"]] = 0
        logits[i, d["whi"]] = 0
    if screen == "intended":
        weights *= agreed
    if screen == "aligned":
        weights *= agreed & (labels == d["whi"][:, None])
    before, after = losses(
        (mass[:, None], d["lab"][i, intended, None]),
        c[i, intended, None],
        n[:, None],
        k,
        agreed,
    )
    human = (c[:, :6] - k) / (n - k)[:, None]
    model = labels == logits.argmax(axis=1)[:, None]
    fields = {
        "human": human,
        "intended_key": agreed,
        "model": model,
        "unadjusted_model": labels == d["blind"][:, :6].argmax(axis=1)[:, None],
        "human_minus_model": human - model,
        "no_word": c[:, 6, None] / (n - k)[:, None],
        "before": before,
        "after": after,
        "improvement": before - after,
    }
    for name in ["whi", "empha", "gemma"]:
        if name in d:
            fields[name] = labels == d[name][:, None]
    w = weights.sum(axis=1)
    group = np.unique(d["sentences"], return_inverse=True)[1]
    idx = np.random.default_rng(20261121).integers(
        group.max() + 1, size=(10000, group.max() + 1)
    )
    denom = np.bincount(group, weights=w)[idx].sum(axis=1)
    res = {
        "pool": len(n),
        "distinct": int((w > 0).sum()),
        "expected": float(w.sum()),
        "coverage": float(w.mean()),
    }
    for label, v in fields.items():
        num = np.bincount(group, weights=(weights * v).sum(axis=1))
        boot = num[idx].sum(axis=1)[denom > 0] / denom[denom > 0]
        res[label] = [float(num.sum() / w.sum()), *np.percentile(boot, [2.5, 97.5])]
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    with np.load(args.file) as raw:
        ok = raw["counts"].sum(axis=1) >= 5
        d = {k: raw[k][ok] for k in raw.files}
    out = {
        "eligible": int(ok.sum()),
        "votes": int(d["counts"].sum()),
        "duration_quartiles": np.percentile(d["duration"], [25, 50, 75]).tolist(),
        "mass_quartiles": np.percentile(d["lab"].sum(axis=1), [25, 50, 75]).tolist(),
    }
    rounds = {}
    for name, k, screen in [
        ("requested", 0, ""),
        ("one", 1, ""),
        ("two", 2, ""),
        ("unanimous", 3, ""),
        ("disagree", 3, "disagree"),
        ("intended", 3, "intended"),
        ("aligned", 3, "aligned"),
    ]:
        rounds[name] = split(d, k, screen)
    if args.json:
        print(json.dumps({**out, **rounds}, indent=2))
    else:
        print(out)
        for name, row in rounds.items():
            print(name, "expected / pool", round(row["expected"], 2), "/", row["pool"])
            for metric in [
                "human",
                "model",
                "unadjusted_model",
                "whi",
                "empha",
                "gemma",
                "no_word",
                "intended_key",
                "human_minus_model",
                "before",
                "after",
                "improvement",
            ]:
                if metric in row:
                    print(" ", metric, *(round(x, 6) for x in row[metric]))


if __name__ == "__main__":
    main()
