"""Fit the same reranker on 64 votes from human, vision and flow teachers."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnostics import stats
from rank import correct, feature_sets, label_scores, ridge

LABELS = Path(__file__).resolve().parents[1] / "teacher" / "teachers.jsonl"


def family_indices(keys):
    return [np.flatnonzero(keys == k) for k in np.unique(keys)]


def bootstrap(x, labels, groups, test_x, verdict, test_groups):
    """Resample the matched teacher panel and test scenes, refitting both students."""
    train_families = family_indices(groups)
    test_families = family_indices(test_groups)
    rng = np.random.default_rng(7242)

    def draw(families):
        ids = rng.integers(len(families), size=len(families))
        return np.concatenate([families[k] for k in ids])

    samples = []
    for _ in range(5000):
        i = draw(train_families)
        j = draw(test_families)
        pred = ridge(x[i], labels[i, :2], test_x[j])
        scores = correct(pred, verdict[j, None]).mean(axis=0)
        samples.append(scores[0] - scores[1])
    return (100 * np.quantile(samples, [0.025, 0.975])).tolist()


def analyze(data, y):
    teachers = {
        r["pair_id"]: r for r in map(json.loads, LABELS.read_text().splitlines())
    }
    ids = data["ids"]
    train = np.random.default_rng(8271).choice(
        np.flatnonzero(data["split"] == "train"), 64, replace=False
    )
    assert set(ids[train]) == set(teachers)
    test = (data["split"] == "test") & (y != 0)
    groups = data["groups"]
    assert not set(groups[train]) & set(groups[test])
    votes = np.array([teachers[i]["votes"] for i in ids[train]])
    consensus = np.array([teachers[i]["winner"] for i in ids[train]])
    assert np.array_equal(np.median(votes, axis=1), consensus)
    sets, auto = feature_sets(data)
    sources = ["human", "vision", "commands", "reader1", "reader2", "reader3"]
    labels = np.column_stack((y[train], consensus, np.sign(auto["prob"][train]), votes))
    results = {}
    for kind in ["id", "summary", "compact"]:
        x = sets[kind]
        scores = correct(ridge(x[train], labels, x[test]), y[test, None])
        results[kind] = {
            "successes": dict(zip(sources, scores.sum(axis=0).tolist())),
            "n": len(scores),
            "human_minus_vision_pp": stats(scores[:, 0] - scores[:, 1], groups[test]),
            "human_minus_commands_pp": stats(scores[:, 0] - scores[:, 2], groups[test]),
        }
    x = sets["compact"]
    results["compact"]["training_and_test_interval_pp"] = bootstrap(
        x[train], labels, groups[train], x[test], y[test], groups[test]
    )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("labels", type=Path)
    args = p.parse_args()
    data = dict(np.load(args.features))
    y = label_scores(args.labels, data["ids"])
    print(json.dumps(analyze(data, y), indent=2))


if __name__ == "__main__":
    main()
