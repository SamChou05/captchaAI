"""Which generated outputs with a numerical requirement should pass a lab's filter?"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from value import fit


def top(p, groups, share):
    selection = np.zeros(len(p), bool)
    cutoff = np.full_like(p, np.inf)
    for g in np.unique(groups):
        ids = np.flatnonzero(groups == g)
        order = ids[np.argsort(-p[ids], kind="stable")]
        k = int(np.round(len(ids) * share))
        selection[order[:k]] = True
        if 0 < k < len(ids):
            cutoff[ids] = (p[order[k - 1]] + p[order[k]]) / 2
    return selection, cutoff


def record(trials, rule, subset, outcomes, noun):
    count = np.bincount(noun, weights=subset)
    hit = np.bincount(noun, weights=subset * outcomes)
    trials[rule].append((count, hit))


def analyze(d, repeats):
    keep = d["test"]
    labels = d["counts"] == d["target"][:, None]
    intended = d["target"][keep]
    voters = np.unique(d["people"])
    _, noun_id = np.unique(d["noun"][keep], return_inverse=True)
    # We fit using one set of workers and use the other set only for evaluation.
    rng = np.random.default_rng(44208)
    shares = [0.25, 0.40, 0.5]
    trials = {
        f"{scope}_{s}": defaultdict(list)
        for scope in ["all", "stratified"]
        for s in shares
    }
    pool = []
    for _ in range(repeats):
        author_ids = rng.permutation(voters)[: len(voters) // 2]
        author = np.isin(d["people"], author_ids)
        p, m = fit(d["features"], labels, ~keep, author)
        a = author[keep]
        use = a.any(axis=1) & (~a).any(axis=1)
        pool.append(use.sum())
        a = a[use]
        value = labels[keep][use]
        y = (value * ~a).sum(axis=1) / (~a).sum(axis=1)
        p = p[use]
        noun = noun_id[use]
        assert noun.max() == noun_id.max()
        high = (m * p + 1) / (m + 1)
        low = m * p / (m + 1)
        for _ in range(4):
            # Uniformly sample one real reviewer, drawn independently per image.
            index = (rng.random(a.shape) + a).argmax(axis=1)
            assert a[np.arange(len(a)), index].all()
            updated = (m * p + value[np.arange(len(a)), index]) / (m + 1)
            draw = rng.choice(len(y), 64, replace=False)
            for name, groups in [
                ("all", np.zeros(len(p))),
                ("stratified", intended[use]),
            ]:
                for share in shares:
                    trial = trials[f"{name}_{share}"]
                    chosen, tau = top(p, groups, share)
                    evi = (
                        p * np.maximum(high - tau, 0)
                        + (1 - p) * np.maximum(low - tau, 0)
                        - np.maximum(p - tau, 0)
                    )
                    assert evi.min() > -1e-9
                    review = np.argsort(-evi, kind="stable")[:64]
                    for field, val in d.items():
                        if field.startswith("raw_"):
                            included, _cutoff = top(val[keep][use], groups, share)
                            record(trial, field, included, y, noun)
                            if name == "all" and share == 0.4:
                                # Post-hoc simple check. Review an equal number just
                                # above and below the raw model's acceptance cutoff.
                                order = np.argsort(-val[keep][use], kind="stable")
                                k = included.sum()
                                boundary = order[k - 32 : k + 32]
                                assert len(boundary) == 64
                                positive = value[boundary, index[boundary]]
                                promote = np.argsort(
                                    -positive.astype(int), kind="stable"
                                )
                                chosen_raw = included.copy()
                                chosen_raw[boundary] = False
                                chosen_raw[boundary[promote[:32]]] = True
                                record(trial, "review_" + field, chosen_raw, y, noun)
                    record(trial, "model", chosen, y, noun)
                    for policy, idx in [
                        ("targeted", review),
                        ("random", draw),
                        ("all", slice(None)),
                    ]:
                        mixed = p.copy()
                        mixed[idx] = updated[idx]
                        scores, _ = top(mixed, groups, share)
                        assert scores.sum() == chosen.sum()
                        record(trial, policy, scores, y, noun)
    return {
        "pool_avg": np.mean(pool),
        **{name: report(trial) for name, trial in trials.items()},
    }


def report(trial):
    denom = np.asarray(trial["model"])[0].shape[-1]
    draw = np.random.default_rng(3145).integers(denom, size=(5000, denom))
    out = {}
    boots = {}
    for name, values in trial.items():
        count, hit = np.mean(values, axis=0)
        boots[name] = hit[draw].sum(1) / count[draw].sum(1)
        out[name] = hit.sum() / count.sum()
    for name in ["model", "random", *[k for k in trial if k.startswith("raw_")]]:
        effect = boots["targeted"] - boots[name]
        out["targeted_vs_" + name] = [
            out["targeted"] - out[name],
            *np.percentile(effect, [2.5, 97.5]),
        ]
    for field in trial:
        if field.startswith("review_"):
            base = field[7:]
            delta = boots[field] - boots[base]
            out[field + "_gain"] = [
                out[field] - out[base],
                *np.percentile(delta, [2.5, 97.5]),
            ]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--reps", type=int, default=50)
    opt = ap.parse_args()
    with np.load(opt.data) as data:
        print(json.dumps(analyze(dict(data), opt.reps), indent=2))
