"""Do 64 targeted human corrections improve a count model trained on 512 images?"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
source = Path(os.environ.get("COUNT_TRANSFER", root.parent / "transfer"))
sys.path.insert(0, str(source))
from replay import adjust, automatic, distribution, features, workers


def rescale(raw, is_present):
    nonzero = raw[:, 1:] + 1e-8
    nonzero /= nonzero.sum(axis=1, keepdims=True)
    return np.column_stack([1 - is_present, is_present[:, None] * nonzero])


def comparison(data, presence, repeats, local):
    assert min(data["codex"]) >= 0
    train = np.flatnonzero(data["split"] == "train")
    test = np.flatnonzero(data["split"] == "test")
    assert len(train) == 635 and len(test) == 640
    group = data["dataset_id"][test].reshape(-1, 5)
    assert (group == group[:, :1]).all()
    assert set(data["noun"][train]).isdisjoint(set(data["noun"][test]))
    allowed = workers(data, train, test, True)
    valid = allowed[test]
    assert not np.intersect1d(
        data["annot_ids"][test][valid], data["annot_ids"][train][allowed[train]]
    ).size
    pool = train[allowed[train].any(1)]

    models, _, _ = automatic(data)
    raw = models["Qwen + Molmo + Codex"]
    experts = ["molmo", "molmo_points"]
    if not local:
        experts.append("codex")
    x, _ = features(data, experts)
    prior = models["Local models"] if local else raw
    labels = data["answers"].clip(max=9)
    teacher = raw.copy()
    is_present = None
    if presence is not None:
        is_present = np.array([presence[k] for k in data["id"]])
        fixed = rescale(raw, is_present)
        own = rescale(prior, is_present)
        x = np.concatenate([x, own[:, :, None]], axis=-1)
        teacher = (fixed + raw) / 2
        prior = (own + prior) / 2
        models["presence"] = fixed
    models["teacher"] = teacher
    models["prior"] = prior
    assert np.allclose(teacher.sum(axis=1), 1)
    entropy = -(teacher * np.log(teacher + 1e-12)).sum(axis=1)

    # Hard numeric responses, capped and scored the same way as the primary transfer study.
    truth = labels[test, :, None] == np.arange(10)
    shares = (truth * valid[:, :, None]).sum(axis=1) / valid.sum(axis=1, keepdims=True)
    target = data["target"][test]
    idx = np.arange(len(target))
    observed = shares[idx, target]
    selected = (shares.max(axis=1) >= 0.8) & (valid.sum(axis=1) >= 3)
    metrics = defaultdict(list)
    answers = defaultdict(list)

    def record(name, p):
        pred = p.argmax(axis=1)
        match = shares[idx, pred]
        prob = p[idx, target]
        brier = prob * prob + observed * (1 - 2 * prob)
        mode = pred == shares.argmax(1)
        bestscores = prob.reshape(-1, 5)
        best = bestscores == bestscores.max(1, keepdims=True)
        best_match = (observed.reshape(-1, 5) * best).sum(1) / best.sum(1)
        # Fractional tie handling at cutoff keeps capacity fixed.
        capacity = 256
        cutoff = np.sort(prob)[-capacity]
        keep = (prob > cutoff).astype(float)
        keep[prob == cutoff] = (capacity - keep.sum()) / (prob == cutoff).sum()
        metrics[name].append(
            [
                match.mean(),
                mode[selected].mean(),
                brier.mean(),
                best_match.mean(),
                (keep @ observed) / capacity,
            ]
        )
        answers[name].append(match)

    for name, p in models.items():
        record(name, p[test])
    rng = np.random.default_rng(9952)
    for _ in range(repeats):
        chosen = rng.choice(pool, 512, replace=False)
        assigned = (rng.random(allowed.shape) + allowed).argmax(axis=1)
        assert np.all(allowed[chosen, assigned[chosen]])
        human = np.zeros_like(teacher)
        human[chosen] = distribution(labels[chosen, assigned[chosen]])
        if "range" in data:
            exact = chosen[~data["range"][chosen, assigned[chosen]]]
            record("human512_exact", adjust(x, prior, exact, test, human))
        record("codex512", adjust(x, prior, chosen, test, models["Codex"]))
        record("pseudo512", adjust(x, prior, chosen, test, teacher))
        record("human512", adjust(x, prior, chosen, test, human))
        choices = {
            "random64": chosen[:64],
            "entropy64": chosen[np.argsort(-entropy[chosen])[:64]],
        }
        if is_present is not None:
            mismatch = abs(raw[:, 0] - (1 - is_present))
            choices["contradiction64"] = chosen[np.argsort(-mismatch[chosen])[:64]]
        for name, review in choices.items():
            hybrid = teacher.copy()
            hybrid[review] = human[review]
            record(name, adjust(x, prior, chosen, test, hybrid))
            record(name + "_alone", adjust(x, prior, review, test, human))
    names = [
        "rater_agreement",
        "consensus_accuracy",
        "prompt_brier",
        "best_of_five",
        "precision_at_40",
    ]
    observed_metrics = {
        key: dict(zip(names, np.mean(v, axis=0))) for key, v in metrics.items()
    }
    noun, labels_index = np.unique(data["noun"][test], return_inverse=True)
    counts = np.bincount(labels_index)
    draws = np.random.default_rng(7751).integers(len(noun), size=(5000, len(noun)))
    delta = {}
    conditions = [*choices, "human512", "random64_alone", "entropy64_alone"]
    if "range" in data:
        conditions.append("human512_exact")
    for condition in conditions:
        for ref in [
            "pseudo512",
            "teacher",
            "prior",
            "codex512",
            "Qwen + Molmo + Codex",
            "All models",
            "random64",
        ]:
            z = np.mean(answers[condition], axis=0) - np.mean(answers[ref], axis=0)
            totals = np.bincount(labels_index, weights=z)
            est = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            delta[condition + " vs " + ref] = [
                z.mean(),
                *np.percentile(est, [2.5, 97.5]),
            ]
    return {
        "train_pool": len(pool),
        "test": len(test),
        "high_consensus": int(selected.sum()),
        "training_raters": len(np.unique(data["annot_ids"][train][allowed[train]])),
        "test_raters": len(np.unique(data["annot_ids"][test][valid])),
        "scores": observed_metrics,
        "paired_agreement_changes": delta,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presence", type=Path)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--ranges", type=Path)
    parser.add_argument("--repeats", type=int, default=32)
    args = parser.parse_args()
    with np.load(source / "cases.npz") as file:
        data = dict(file)
    if args.ranges:
        with np.load(args.ranges) as file:
            assert np.array_equal(data["id"], file["id"])
            data["range"] = file["range"]
    present = None
    if args.presence:
        with args.presence.open() as stream:
            present = {r["id"]: r["p_present"] for r in map(json.loads, stream)}
    print(json.dumps(comparison(data, present, args.repeats, args.local), indent=2))
