"""Evaluate held-out image decisions and exact or noisy one-glyph review."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from data import load, reader
from literal import literal
from metrics import boot, ci, confusion, gain
from model import cutoff, joint, residual
from triage import focus, noise


def save(path, v):
    Path(path).write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def binary(t, p):
    return dict(
        **confusion(t, p > 0.5),
        brier=float(np.mean((p - t) ** 2)),
        ap=float(average_precision_score(t, p)),
    )


def prob(p, top):
    s = p[:, 0] + p[:, 2]
    neg = p[:, 2] / np.maximum(s, 1.0e-8)
    return np.where(top, 1.0, neg)


def compare(d, readers, p, fixed, w):
    y = d["defect"]
    after = prob(p, d["top"])
    auto = 1 - p[:, 0]
    out = dict(
        auto=binary(y, auto),
        review=binary(y, after),
        effect=confusion(y, after > 0.5, auto > 0.5),
        review_gain=gain(w, y, after > 0.5, auto > 0.5),
        top_only_gain=gain(w, y, d["top"], auto > 0.5),
        fixed_gain=gain(w, y, auto > 0.5, fixed),
    )
    out["focus"] = focus(d, p, w, readers)
    return out


def remaining(d, blind):
    r = d["n"] >= 2
    z = d["other"][r]
    p = residual(d, blind)
    q = residual(d, blind, True)
    w = boot(d["group"][r])
    return dict(
        n=len(p),
        positive=int(z.sum()),
        prior=binary(z, p),
        revealed=binary(z, q),
        brier_reduction=ci(w, (p - z) ** 2 - (q - z) ** 2),
        accuracy_gain=gain(w, z, q > 0.5, p > 0.5),
    )


def main():
    d = load(True)
    ids = d["sample"][d["starts"]]
    informed = reader(ids, Path("informed.csv"))
    independent = d["blind"]
    readers = dict(
        independent=independent,
        informed=informed,
        ensemble=(informed + independent) / 2,
    )
    Path("results").mkdir(exist_ok=True)
    save("results/literal.json", literal(d, readers))
    gt = d["defect"]
    w = boot(d["group"])
    fixed = d["flags"] > 0
    cutoff_choice, ts = cutoff(d)
    results = {
        "cutoff": confusion(gt, cutoff_choice),
        "thresholds": ts,
        "n": len(gt),
        "groups": len(set(d["group"])),
    }
    noise_results = {}
    other = {}
    preds = {}
    for name, pred in [("scores", None), *readers.items()]:
        d["blind"] = pred
        has = pred is not None
        arms, weights = joint(d, has)
        model = arms["stack"]
        preds[name] = model
        res = compare(d, readers, model, fixed, w)
        res["weights"] = weights
        res["arms"] = {
            k: dict(auto=binary(gt, 1 - p[:, 0]), review=binary(gt, prob(p, d["top"])))
            for k, p in arms.items()
        }
        res["auto_gain_vs_scores"] = gain(
            w, gt, model[:, 0] < 0.5, preds["scores"][:, 0] < 0.5
        )
        results[name] = res
        if name in ("scores", "independent", "ensemble"):
            noise_results[name] = noise(d, model, w)
            other[name] = remaining(d, has)
        print(name, res["auto"], res["review"], flush=True)
    save("results/learned.json", results)
    save("results/noise.json", noise_results)
    save("results/other.json", other)
    with open("results/predictions.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "image_id",
                "group",
                "fold",
                "chosen",
                "glyphs",
                "flagged",
                "top_error",
                "other_error",
                *[
                    name + "_" + state
                    for name in preds
                    for state in ("clean", "top", "other_only")
                ],
            ]
        )
        for i, im in enumerate(d["image_id"]):
            writer.writerow(
                [
                    im,
                    d["group"][i],
                    d["fold"][i],
                    ids[i],
                    d["n"][i],
                    d["flags"][i],
                    int(d["top"][i]),
                    int(d["other"][i]),
                    *np.concatenate([p[i] for p in preds.values()]),
                ]
            )


if __name__ == "__main__":
    main()
