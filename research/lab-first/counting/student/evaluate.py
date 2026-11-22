"""Evaluate the frozen count students and both external replications."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import exact, source

METRICS = [
    "individual_agreement",
    "high_consensus_accuracy",
    "target_brier",
    "best_of_five",
    "top40_target_share",
]
EVAL_METRICS = ["target_brier", "top40_target_share"]


def retained(probability, truth, weights):
    """Recompute a top-40% shortlist, with fractional inclusion for cutoff ties."""
    order = np.argsort(-probability, kind="stable")
    groups = np.r_[0, 1 + np.flatnonzero(np.diff(probability[order]))]
    weights = weights[:, order]
    count = np.add.reduceat(weights, groups, axis=1)
    score = np.add.reduceat(weights * truth[order], groups, axis=1)
    limit = np.maximum(1, np.round(0.4 * weights.sum(1)))
    use = np.clip(limit[:, None] - count.cumsum(1) + count, 0, count)
    return ((score / np.maximum(count, 1)) * use).sum(1) / limit


def truth_fields(counts, allowed, targets):
    assert allowed.any(1).all()
    votes = ((counts[:, :, None] == np.arange(10)) * allowed[:, :, None]).sum(
        1
    ) / allowed.sum(1, keepdims=True)
    modal = votes.argmax(1)
    high = (votes.max(1) >= 0.8) & (allowed.sum(1) >= 3)
    match = votes[np.arange(len(votes)), targets]
    return {"votes": votes, "modal": modal, "high": high, "match": match}


def measure(outcome, choice, prob, weights):
    truth = outcome["match"]
    brier = (weights @ (prob * prob - 2 * prob * truth + truth)) / weights.sum(1)
    top = retained(prob, truth, weights)
    if "votes" not in outcome:
        return np.column_stack((brier, top))
    high = outcome["high"]
    agreed = outcome["votes"][np.arange(len(truth)), choice]
    first = (weights @ agreed) / weights.sum(1)
    accuracy = (weights @ (high & (choice == outcome["modal"]))) / (weights @ high)
    by_prompt = prob.reshape(-1, 5)
    picks = by_prompt == by_prompt.max(axis=1, keepdims=True)
    value = (picks * truth.reshape(-1, 5)).sum(1) / picks.sum(1)
    selected = (weights[:, ::5] @ value) / weights[:, ::5].sum(1)
    return np.column_stack((first, accuracy, brier, selected, top))


def summarize(name, truth, groups, boots):
    unique, idx = np.unique(groups, return_inverse=True)
    n = len(unique)
    rng = np.random.default_rng(523613)
    draw = rng.multinomial(n, np.ones(n) / n, boots)
    weights = np.vstack([np.ones(len(groups)), draw[:, idx]]).astype("float32")
    values = {}
    scores = {}
    with np.load(ROOT / (name + ".npz")) as f:
        for k in f.files:
            if not k.endswith("__count"):
                continue
            model = k.split("__")[0]
            estimates = []
            for predicted, p in zip(f[k], f[model + "__prob"], strict=True):
                estimates.append(measure(truth, predicted, p, weights))
            mean = np.mean(estimates, axis=0)
            values[model] = mean
            scores[model] = {
                "mean": mean[0].tolist(),
                "draw_sd": np.std([v[0] for v in estimates], axis=0).tolist(),
            }
    compare = [
        ("human", k)
        for k in ("teacher", "teacher_hard", "codex", "zero_shot", "intended")
    ]
    compare += [
        ("uncertain64", k)
        for k in (
            "teacher",
            "uncertain64_teacher_hard",
            "uncertain64_codex",
            "uncertain64_shuffle",
            "random64",
        )
    ]
    ci = {}
    if boots:
        for a, b in compare:
            diff = values[a] - values[b]
            ci[a + " vs " + b] = np.stack(
                [diff[0], *np.quantile(diff[1:], [0.025, 0.975], axis=0)], axis=-1
            ).tolist()
    return {
        "images": len(groups),
        "clusters": n,
        "consensus": int(truth["high"].sum()) if "high" in truth else None,
        "fields": METRICS if "high" in truth else EVAL_METRICS,
        "scores": scores,
        "delta95": ci,
    }


def run(boots=2000):
    data = source()
    ids = data["test"]
    outcomes = {}
    for name, allowed in [
        ("muse_b", data["allowed"][ids]),
        ("muse_b_all_workers", np.ones((640, 5), bool)),
    ]:
        truth = truth_fields(data["counts"][ids], allowed, data["target"][ids])
        outcomes[name] = summarize("original", truth, data["noun"][ids], boots)
    with gzip.open(ROOT / "external_cases.json.gz", "rt") as f:
        external = json.load(f)
    rows = external["fresh"]
    counts = np.full((len(rows), 5), -2, int)
    for i, r in enumerate(rows):
        votes = r["raw_votes"]
        counts[i, : len(votes)] = [exact(x) for x in votes]
    outcomes["fresh_numeric"] = summarize(
        "fresh",
        truth_fields(counts, counts != -2, [x["target"] for x in rows]),
        [r["noun"] for r in rows],
        boots,
    )
    rows = external["eval"]
    match = np.array([np.mean(r["raw_votes"]) for r in rows])
    outcomes["evalmuse"] = summarize(
        "eval", {"match": match}, [r["dataset_id"] for r in rows], boots
    )
    return outcomes


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
