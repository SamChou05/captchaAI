"""Score the single archived model read against the original rendered comparisons."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import (
    FEATURES,
    SUBSETS,
    credit,
    design,
    expand_votes,
    kernels,
    load_study,
    predict,
    representation,
    unambiguous,
)


def packet(test):
    pool = unambiguous(test)
    pool = pool[pool[:, 3:].sum(axis=1) >= 4]
    rng = np.random.default_rng(168091)
    rows = pool[rng.choice(len(pool), 48, replace=False)].copy()
    flip = rng.random(len(rows)) < 0.5
    rows[flip] = rows[flip][:, [0, 2, 1, 4, 3]]
    return rows[:, :3], rows[:, 3], rows[:, 4]


def choices():
    path = Path(__file__).with_name("choices.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["item_id"] for r in records] == [f"M{i:03}" for i in range(1, 49)]
    assert all(r["choice"] in ("A", "B") for r in records)
    return np.array([r["choice"] == "A" for r in records], float)


def baselines(study, items):
    raw = kernels(study, "lagunas")
    train = expand_votes(unambiguous(study["train"]))
    rng = np.random.default_rng(509)
    blend = "dino+resnet"
    preds = {key: [] for key in [*FEATURES, blend, "metric2048"]}
    for ref, a, b in items:
        fit = np.ones(len(raw[0]), dtype=bool)
        fit[[ref, a, b]] = False
        pool = train[fit[train].all(axis=1)]
        k, z = representation(raw, fit)
        diff = k[:, ref, a] - k[:, ref, b]
        for key, d in zip(FEATURES, diff, strict=True):
            preds[key].append(credit(d))
        preds[blend].append(credit(diff[SUBSETS[blend]].mean()))
        test = np.array([[ref, a, b]])
        scores = []
        for _ in range(3):
            examples = pool[rng.choice(len(pool), 2048, replace=False)]
            x = design(k, z, examples)
            margin = predict(x, k, z, test)[0]
            scores.append(credit(margin))
        preds["metric2048"].append(np.mean(scores))
    return {key: np.array(v) for key, v in preds.items()}


def main():
    study = load_study(__doc__)
    items, a, b = packet(study["test"])
    n = a + b
    strict = a != b
    unanimous = np.minimum(a, b) == 0
    preds = baselines(study, items)
    preds["codex"] = choices()
    preds["sample_majority"] = credit(a - b)
    wins = {name: p * a + (1 - p) * b for name, p in preds.items()}
    major = {name: (a > b) * p + (b > a) * (1 - p) for name, p in preds.items()}
    # Expected counts over all possible held-out individual votes for each item.
    wins["other_voter"] = (a * (a - 1) + b * (b - 1)) / (n - 1)
    wins["majority_of_others"] = a * credit(a - 1 - b) + b * credit(b - 1 - a)
    result = {
        "items": len(n),
        "votes": int(n.sum()),
        "strict_majorities": int(strict.sum()),
        "unanimous": int(unanimous.sum()),
        "unanimous_codex_hits": int(major["codex"][unanimous].sum()),
        "individual_pct": {key: 100 * w.sum() / n.sum() for key, w in wins.items()},
        "majority_pct": {key: 100 * w.sum() / strict.sum() for key, w in major.items()},
    }
    boot = np.random.default_rng(655).integers(len(n), size=(20000, len(n)))

    def interval(num, denom):
        values = 100 * num[boot].sum(axis=1) / denom[boot].sum(axis=1)
        return np.percentile(values, [2.5, 97.5]).tolist()

    result["codex_95_pct"] = {
        "individual": interval(wins["codex"], n),
        "majority": interval(major["codex"], strict),
    }
    result["individual_codex_minus_95_pp"] = {
        key: interval(wins["codex"] - wins[key], n)
        for key in [
            "dino",
            "dino+resnet",
            "metric2048",
            "other_voter",
            "majority_of_others",
        ]
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
