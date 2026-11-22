"""Predict whether a new person sees the requested count, before and after a tap."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, digamma, expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import UNSURE, count, read, split, summary


def features(root, models):
    rows = read(root / "labels.jsonl")
    names = {}
    for path in models:
        names[path.stem] = {r["id"]: r for r in read(path)}
        rows = [r for r in rows if r["id"] in names[path.stem]]
    assert "qwen" in names
    target = np.array([r["target"] for r in rows])
    cue = np.array([r["prompt_type"] != "numeric_simple" for r in rows])
    votes = np.array([[count(v) for v in r["raw_answers"]] for r in rows])
    people = np.array([r["annot_ids"] for r in rows])
    _, inverse = np.unique(people, return_inverse=True)
    people = inverse.reshape(people.shape)
    noun = np.array([r["noun"] for r in rows])
    test = np.array([r["split"] == "test" for r in rows])
    assert set(noun[test]).isdisjoint(noun[~test])
    assert test.sum() == 640
    qwen = names["qwen"]
    probs = np.array([qwen[r["id"]]["probs"] for r in rows])
    p = probs[np.arange(len(target)), target]
    pred = probs.argmax(-1)
    columns = [
        target,
        cue,
        p,
        logit(np.clip(p, 0.001, 0.999)),
        probs.max(-1),
        probs[:, 0],
        abs(target - pred),
    ]
    raw = {"raw_qwen": p}
    tallies = [pred == target]
    for name, lookup in names.items():
        if name == "qwen":
            continue
        estimates = np.array([count(lookup[r["id"]]["count"]) for r in rows])
        tallies.append(estimates == target)
        if name in ("reader", "molmopoint"):
            raw["raw_" + name] = (estimates == target) + p * 0.01
        columns.extend(
            [
                estimates == target,
                estimates == pred,
                np.minimum(abs(estimates - target), 3),
            ]
        )
    raw["raw_vote"] = np.mean(tallies, axis=0) + p * 0.01
    return {
        **raw,
        "counts": votes,
        "people": people,
        "noun": noun,
        "target": target,
        "test": test,
        "qwen": pred,
        "features": np.column_stack(columns).astype(float),
    }


def fit(features, truth, train, valid):
    mu = features[train].mean(axis=0)
    std = features[train].std(axis=0).clip(1e-3)
    x = np.column_stack([np.ones(len(features)), (features - mu) / std])
    hits = (truth[train] * valid[train]).sum(1)
    miss = ((~truth[train]) * valid[train]).sum(1)

    def objective(theta):
        t = x[train] @ theta[:-1]
        mass = np.exp(theta[-1])
        a = mass * expit(t)
        b = mass * expit(-t)
        loglik = betaln(a + hits, b + miss) - betaln(a, b)
        common = digamma(mass) - digamma(mass + hits + miss)
        d1 = digamma(a + hits) - digamma(a)
        d0 = digamma(b + miss) - digamma(b)
        grad_t = a * b / mass * (d1 - d0)
        grad_mass = a * d1 + b * d0 + mass * common
        gradient = np.r_[x[train].T @ grad_t, grad_mass.sum()]
        # Fixed weak ridge penalty on coefficients, leaving concentration free.
        return -loglik.sum() + np.dot(theta[:-1], theta[:-1]), -gradient + np.r_[
            2 * theta[:-1], 0.0
        ]

    result = minimize(
        objective,
        np.zeros(x.shape[-1] + 1),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-8, 8)] * x.shape[-1] + [(-5.0, 8.0)],
    )
    if not result.success:
        raise RuntimeError(result.message)
    return expit(x[~train] @ result.x[:-1]), np.exp(result.x[-1])


def evaluate(d):
    keep = d["test"]
    who = d["people"][keep]
    outcome = d["counts"] == d["target"][:, None]
    mass = np.zeros(who.shape)
    prior = np.zeros(who.shape)
    for person in np.unique(who):
        matched = who == person
        p, m = fit(d["features"], outcome, ~keep, d["people"] != person)
        mass[matched] = m
        prior[matched] = np.broadcast_to(p[:, None], who.shape)[matched]
    y = d["counts"][keep]
    target = d["target"][keep]
    n = target[:, None]
    agg = {
        "training": int((~keep).sum()),
        "test": len(y),
        "rater_count": len(np.unique(who)),
        "effective_prior": float(np.median(mass)),
    }
    for k in range(4):
        key, lo, hi, vote, audit, role = split(y, target, k)
        exact = (lo == hi) & (hi != UNSURE)
        accepted = (vote == lo) | (vote == hi)
        current = role[:, k + 1]
        total = mass[:, current] + k
        # Give the lab the actual ratings used to establish the answer key.
        hits = prior[:, current] * mass[:, current] + (key == n[:, :, None]).sum(2)
        before = (audit == n) - hits / total
        after = (audit == n) - (hits + (vote == n)) / (total + 1)
        change = before**2 - after**2
        measures = {
            "before": before**2,
            "all_after": after**2,
            "all_gain": change,
            "accepted_only_gain": change * accepted,
            "accepted": accepted,
        }
        if k:
            # An accepted exact answer duplicates the key. Test whether simply
            # increasing its weight gives the same improvement at zero label cost.
            z = (key == n[:, :, None]).mean(2)
            copy = (audit == n) - (hits + z) / (total + 1)
            measures.update(
                copy_gain=before**2 - copy**2,
                gain_over_copy=copy**2 - after**2,
                key_only_brier=((audit == n) - z) ** 2,
            )
        groups = {"exact": exact}
        if k == 2:
            groups.update(
                split=(hi == lo + 1) & (hi != UNSURE),
                disagree=exact & (d["qwen"][keep, None] != lo),
                zero=exact & (lo == 0),
                positive=exact & (lo > 0),
            )
        for name, mask in groups.items():
            agg[f"{k}_{name}"] = summary(mask, measures, d["noun"][keep])
    return agg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path, nargs="*")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.data.is_dir():
        values = features(args.data, args.models)
        if args.save:
            np.savez_compressed(args.save, **values)
    else:
        with np.load(args.data) as file:
            values = dict(file)
    print(json.dumps(evaluate(values), indent=2))
