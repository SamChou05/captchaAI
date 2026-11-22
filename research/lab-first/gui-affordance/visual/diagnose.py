"""After inference, check whether the frozen model distinguishes targets on the same screen."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def ordering(groups):
    """Order every majority-positive/negative pair within a group by the raw visual logit."""
    counts = Counter(wins=0, losses=0, ties=0, groups=0)
    for group in groups:
        pos = [p for y, p in group if y]
        neg = [p for y, p in group if not y]
        if not pos or not neg:
            continue
        counts["groups"] += 1
        d = np.subtract.outer(pos, neg)
        counts["wins"] += int((d > 0).sum())
        counts["losses"] += int((d < 0).sum())
        counts["ties"] += int((d == 0).sum())
    n = counts["wins"] + counts["ties"] + counts["losses"]
    return {**counts, "pairs": n, "auc": (counts["wins"] + counts["ties"] / 2) / n}


def main():
    source = {
        f"{r['img_id']}_{r['object_id']}": r
        for r in rows(ROOT.parent / "data" / "manifest.jsonl")
    }
    scores = rows(ROOT / "qwen.jsonl")
    keys = [r["key"] for r in scores]
    assert len(keys) == len(set(keys))
    with np.load(ROOT / "features.npz") as f:
        assert keys == f["keys"].tolist()
        features = f["features"].astype(np.float32)
    assert features.shape == (len(keys), 4096)
    assert np.isfinite(features).all()
    norm_error = np.max(np.abs(np.linalg.norm(features, axis=1) - 1))
    totals = Counter()
    by_flag = {True: defaultdict(list), False: defaultdict(list)}
    test = []
    for row in scores:
        r = source[row["key"]]
        totals[r["split"]] += 1
        if r["split"] == "test":
            value = (r["raters_marked_tappable"] >= 3, row["qwen_logit"])
            by_flag[r["clickable"]][r["img_id"]].append(value)
            test.append(value)
    mass = [r["mass"] for r in scores]
    results = {
        "counts": totals,
        "max_abs_unit_norm_error": float(norm_error),
        "yes_no_mass_min": min(mass),
        "yes_no_mass_median": float(np.median(mass)),
        "test_majority_positive": sum(tp for tp, _ in test),
        "test_predicted_positive_if_logit_ge_0": sum(p >= 0 for _, p in test),
        "test_agreement_if_logit_ge_0": sum(y == (p >= 0) for y, p in test),
        "test_all_pairs": ordering([test]),
        "test_same_screen_clickable": ordering(by_flag[True].values()),
        "test_same_screen_static": ordering(by_flag[False].values()),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
