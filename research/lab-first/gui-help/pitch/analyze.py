"""Predict a participant's timing from a chat prefix and a feedback bit."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from pitch.source import PROBES, read


def endorsed(ann, turn, target):
    if ann["do_not_surface"]:
        return 0
    if target == "now":
        return int(ann["window_start"] <= turn <= ann["window_end"])
    return int(ann["best_turn"] <= turn)


def participants(row):
    annotations = row["individual_annotations"]
    author = next(a for a in annotations if a["is_author"])
    assert author["phase"] == "construction"
    others = [a for a in annotations if not a["is_author"]]
    independent = [a for a in others if a["phase"] == "cross_annotation"]
    return author, others, independent


def clusters(items):
    # Same topic (including multiple groups) and returning outsider stay together.
    ids = list(range(len(items)))
    first = {}
    for j, row in enumerate(items):
        keys = [("topic", row["topic"]), ("chat", row["conversation_id"])]
        keys.extend(("outsider", s["participant_id"]) for s in row["external"])
        for key in keys:
            if key not in first:
                first[key] = j
            source = ids[first[key]]
            old = ids[j]
            if old != source:
                ids = [source if v == old else v for v in ids]
    return np.unique(ids, return_inverse=True)[1]


def replay(items):
    """Raw outsider placement against each individual original window."""
    counts = {
        "placed": 0,
        "never": 0,
        "inside_author": 0,
        "before_author": 0,
        "after_author": 0,
        "ideal_author": 0,
        "inside_any": 0,
        "ideal_any": 0,
        "inside_envelope": 0,
    }
    for item in items:
        author, _, _ = participants(item)
        anns = item["individual_annotations"]
        for r in item["external"]:
            if not r["turn_selected"]:
                counts["never"] += 1
                continue
            t = int(r["turn_selected"])
            counts["placed"] += 1
            counts["inside_author"] += endorsed(author, t, "now")
            counts["before_author"] += t < author["window_start"]
            counts["after_author"] += t > author["window_end"]
            counts["ideal_author"] += t == author["best_turn"]
            counts["inside_any"] += any(endorsed(a, t, "now") for a in anns)
            counts["ideal_any"] += any(
                t == a["best_turn"] for a in anns if not a["do_not_surface"]
            )
            counts["inside_envelope"] += (
                int(r["earliest_acceptable_turn"])
                <= t
                <= int(r["latest_acceptable_turn"])
            )
    return counts


def lexical(prefix, message):
    words = set(re.findall(r"[a-z]{4,}", message.lower()))
    spoken = set(re.findall(r"[a-z]{4,}", prefix.lower()))
    return len(spoken & words) / max(1, len(words))


def design(items, turn, target, scores):
    features = []
    outcome = []
    member = []
    viewer = []
    cross = []
    for row in items:
        prefix = [t["text"] for t in row["turns"][:turn]]
        message = row["neutralized_ideal_response"]
        features.append(
            [
                row["scenario"] == "trip",
                scores[row["idx"], turn, target],
                scores[row["idx"], turn, "by_now" if target == "now" else "now"],
                lexical(" ".join(prefix), message),
                lexical(" ".join(prefix[-3:]), message),
                np.log1p(sum(map(len, prefix))),
                np.log1p(len(message)),
            ]
        )
        author, others, indep = participants(row)
        outcome.append(endorsed(author, turn, target))
        cross.append(bool(indep))
        member.append(np.mean([endorsed(a, turn, target) for a in (indep or others)]))
        viewer.append(
            np.mean(
                [
                    bool(r["turn_selected"]) and int(r["turn_selected"]) <= turn
                    for r in row["external"]
                ]
            )
        )
    return (
        np.array(features),
        np.array(outcome),
        np.array(member),
        np.array(viewer),
        np.array(cross),
    )


def estimate(train, test, labels):
    """Ridge logistic model with fixed C=.1 and half-count-smoothed intercept."""
    n = len(labels)
    xx = np.column_stack((np.ones(n), train))

    def objective(w):
        z = xx @ w
        loss = (np.logaddexp(0, z) - labels * z).sum() + 5 * (w[1:] @ w[1:])
        grad = xx.T @ (expit(z) - labels)
        grad[1:] += 10 * w[1:]
        # Half a success and half a failure at the mean feature vector avoid
        # diverging estimates when a rare outcome is absent in a sample.
        loss += np.logaddexp(0, w[0]) - 0.5 * w[0]
        grad[0] += expit(w[0]) - 0.5
        return loss, grad

    fit = minimize(objective, np.zeros(xx.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return expit(fit.x[0] + test @ fit.x[1:])


def score(features, outcome, member, viewer, groups):
    """Train on 64 sampled items per fold. Draw one actual label per source/item."""
    rng = np.random.default_rng(32785)
    names = (
        "prior",
        "raw_qwen",
        "calibrated_qwen",
        "context",
        "outsider_train",
        "outsider_received",
        "member_received",
    )
    pred = np.full((50, len(outcome), len(names)), np.nan)
    for train, test in GroupKFold(5).split(features, groups=groups):
        assert not set(groups[train]) & set(groups[test])
        for trial in range(len(pred)):
            ix = rng.choice(train, 64, replace=False)
            scale = features[ix].std(0)
            x = (features - features[ix].mean(0)) / np.maximum(scale, 1e-6)
            y = outcome[ix]
            # Bernoulli with empirical fraction is uniform sampling of one vote.
            b = rng.binomial(1, viewer)
            h = rng.binomial(1, member)
            options = [
                estimate(x[ix, :1], x[test, :1], y),
                expit(features[test, 1]),
                estimate(x[ix, :2], x[test, :2], y),
                estimate(x[ix], x[test], y),
                estimate(x[ix], x[test], b[ix]),
            ]
            for bit in (b, h):
                scale = max(bit[ix].std(), 0.2)
                more = np.column_stack((x, (bit - bit[ix].mean()) / scale))
                options.append(estimate(more[ix], more[test], y))
            pred[trial, test] = np.column_stack(options)
    assert np.isfinite(pred).all()
    return {name: pred[:, :, i] for i, name in enumerate(names)}


def interval(delta, groups):
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=delta)
    available = np.flatnonzero(counts)
    draws = np.random.default_rng(753).choice(available, (5000, len(available)))
    samples = sums[draws].sum(1) / counts[draws].sum(1)
    return {
        "difference": float(delta.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def report(items, groups, t, target, scores):
    features, y, h, b, cross = design(items, t, target, scores)
    preds = score(features, y, h, b, groups)
    loss = {k: ((p - y) ** 2).mean(0) for k, p in preds.items()}
    effects = {}
    for option, ref in [
        ("calibrated_qwen", "prior"),
        ("context", "calibrated_qwen"),
        ("outsider_received", "context"),
        ("member_received", "context"),
        ("outsider_train", "context"),
    ]:
        delta = loss[option] - loss[ref]
        effects[f"{option}_minus_{ref}"] = interval(delta, groups)
        if option in ("outsider_received", "member_received"):
            effects[f"{option}_minus_{ref}_independent_subset"] = interval(
                delta[cross], groups[cross]
            )
    return {
        "n": len(y),
        "author_yes": int(y.sum()),
        "outsider_sent_by": float(b.mean()),
        "member_yes": float(h.mean()),
        "with_independent_member": int(cross.sum()),
        "author_yes_in_independent_subset": int(y[cross].sum()),
        "metrics": {
            k: {
                "brier": float(loss[k].mean()),
                "auc": float(np.mean([roc_auc_score(y, p) for p in preds[k]])),
            }
            for k in preds
        },
        "effects": effects,
    }


def main(folder, margins):
    items = read(folder)
    rows = list(map(json.loads, Path(margins).read_text().splitlines()))
    scores = {(i, t, c): v for i, t, c, v in rows}
    assert set(scores) == {
        (r["idx"], t, c) for r in items for t in PROBES for c in ["now", "by_now"]
    }
    assert len(rows) == len(scores)
    groups = clusters(items)
    out = {"replay": replay(items), "clusters": len(set(groups))}
    for t in PROBES:
        for target in ["by_now", "now"]:
            out[f"{t}_{target}"] = report(items, groups, t, target, scores)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
