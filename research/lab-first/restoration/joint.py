"""Test whether accepting either of two restorations preserves useful human judgments."""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze import fit
from inputs import A, B, load

PERMS = list(itertools.permutations(range(3)))


def summarize(x, mask):
    # Conditional mean over role assignments; each source contributes six trials.
    if not mask.any():
        return None
    return 100 * float(np.sum(x * mask) / mask.sum())


def uncertainty(x, mask):
    valid = mask.any(1)
    sums = (x * mask).sum(1)[valid]
    counts = mask.sum(1)[valid]
    if not len(counts):
        return None
    draw = np.random.default_rng(931).integers(len(counts), size=(5000, len(counts)))
    means = sums[draw].sum(1) / counts[draw].sum(1)
    return (
        np.r_[sums.sum() / counts.sum(), np.quantile(means, [0.025, 0.975])] * 100
    ).tolist()


def crossfit(feats, target, fold, keep):
    out = np.zeros_like(target)
    for i in range(5):
        test = fold == i
        train = ~test & keep
        x = feats[train].reshape(-1, feats.shape[-1])
        y = (target[train].ravel() + 1) * 0.5
        w = fit(x, y, int(train.sum()))
        out[test] = feats[test] @ w
    return out


def calibrated(d, features, keep):
    """Rank choices by estimated chance of appearing in another reviewer's top two."""
    passed = (d["ranks"] <= 2).astype(float).mean(axis=1)
    pairs = passed[:, A] - passed[:, B]
    score = crossfit(features, pairs, d["fold"], keep)
    out = np.zeros_like(passed)
    for j, (a, b) in enumerate(zip(A, B)):
        out[:, a] += score[:, j]
        out[:, b] -= score[:, j]
    return out.argmax(-1)


def measure(d, observer):
    human = d["ranks"]
    scores = d["score"]
    specialist = scores.argmax(1)
    votes = {"specialist": specialist}
    features = d["feat"]
    with observer.open() as f:
        choices = {
            int(r["group"]): "ABCD".index(r["choice"]) for r in csv.DictReader(f)
        }
    assert len(choices) == 200
    votes["model"] = np.array([choices[i] for i in range(1, 201)])
    keep = (np.sort(human, axis=-1) == np.arange(1, 5)).all((1, 2))
    flagged = np.eye(4)[votes["model"]]
    features = np.concatenate(
        [features, (flagged[:, A] - flagged[:, B])[..., None]], axis=-1
    )
    votes["calibrated"] = calibrated(d, features, keep)
    roles = np.array(PERMS).T
    pilot, visitor, audit = [human[:, i, :] for i in roles]
    choices = {"human": visitor.argmin(-1)}
    for k, v in votes.items():
        choices[k] = np.broadcast_to(v[:, None], choices["human"].shape)
    left, right = np.sort(pilot.argsort(-1)[:, :, :2], axis=-1).transpose(2, 0, 1)
    pairid = np.argmax((A == left[:, :, None]) & (B == right[:, :, None]), axis=-1)
    measure = features[np.arange(len(human))[:, None], pairid]
    accepted = {
        key: np.take_along_axis(pilot, s[..., None], axis=-1)[..., 0]
        for key, s in choices.items()
    }
    chosen = (choices["human"] == left).astype(float) - (choices["human"] == right)

    def pref(rank):
        a = np.take_along_axis(rank, left[..., None], axis=-1)[..., 0]
        b = np.take_along_axis(rank, right[..., None], axis=-1)[..., 0]
        return np.sign(b - a)

    base = [measure, pref(pilot)[..., None]]
    methods = {
        "prior": base,
        "with_accepted": base + [chosen[..., None]],
        "with_forced": base + [pref(visitor)[..., None]],
    }
    feats = {k: np.concatenate(v, axis=-1) for k, v in methods.items()}
    same_set = ((pilot <= 2) == (audit <= 2)).all(-1)
    split_top = pilot.argmin(-1) != audit.argmin(-1)
    margins = np.sort(scores, axis=-1)
    closest = (
        np.argsort(
            np.argsort(margins[:, -1] - margins[:, -2], kind="stable"), kind="stable"
        )
        < 50
    )
    subsets = {
        "all": np.ones_like(same_set),
        "top_50": np.broadcast_to(closest[:, None], same_set.shape),
        "generated": np.broadcast_to(~d["pristine"][:, None], same_set.shape),
        "specialist_missed": accepted["specialist"] > 2,
        "pilot_and_auditor_agree_top2": same_set,
        "agreement_top2_split_top1": same_set & split_top,
    }
    subsets["auto_split"] = np.broadcast_to(
        (votes["model"] != specialist)[:, None], same_set.shape
    )
    prior_votes = {
        name: (v == pilot.argmin(-1)) | (v == audit.argmin(-1))
        for name, v in choices.items()
    }
    target = pref(audit)
    estimates = {
        k: np.sign(crossfit(x, target, d["fold"], keep)) for k, x in feats.items()
    }
    # Use identical prior prediction on rejected trials.
    estimates["with_accepted"] = np.where(
        chosen != 0, estimates["with_accepted"], estimates["prior"]
    )
    estimates["pilot_only"] = pref(pilot)
    estimates["one_direct"] = np.where(chosen != 0, chosen, estimates["prior"])
    decisions = {k: 0.5 + 0.5 * target * s for k, s in estimates.items()}
    out = {"excluded_sources": (np.where(~keep)[0] + 1).tolist()}
    for label, cond in [
        ("two_initial_picks_agree", ~split_top),
        ("two_initial_picks_differ", split_top),
    ]:
        chosen_mask = keep[:, None] & cond
        out[label] = {
            "roles": int(chosen_mask.sum()),
            "images": int(chosen_mask.any(1).sum()),
            "accept_either_pct": {
                k: summarize(v, chosen_mask) for k, v in prior_votes.items()
            },
            "human_minus_calibrated_pp": uncertainty(
                prior_votes["human"].astype(float) - prior_votes["calibrated"],
                chosen_mask,
            ),
        }
    for subset, mask in subsets.items():
        mask = mask & keep[:, None]
        report = {
            "images": int(mask.any(1).sum()),
            "roles": int(mask.sum()),
            "accepted_pct": {
                k: [summarize(z <= j, mask) for j in (1, 2, 3)]
                for k, z in accepted.items()
            },
        }
        for k, r in accepted.items():
            if k == "human":
                continue
            report["accept_human_minus_" + k] = uncertainty(
                (accepted["human"] <= 2).astype(float) - (r <= 2), mask
            )
        if subset not in ("pilot_and_auditor_agree_top2", "agreement_top2_split_top1"):
            report["predict_pct"] = {
                k: summarize(v, mask) for k, v in decisions.items()
            }
            delta = decisions["with_accepted"] - decisions["prior"]
            report["gain_pp"] = uncertainty(delta, mask)
            report["gain_on_accepted_pp"] = uncertainty(delta, mask & (chosen != 0))
        out[subset] = report
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observer", type=Path, default=ROOT / "joint-readers/choices.csv")
    p.add_argument(
        "--extended", action="store_true", help="include RQI-LR, MUSIQ and TOPIQ-NR"
    )
    args = p.parse_args()
    print(json.dumps(measure(load(extended=args.extended), args.observer), indent=2))
